"""Game shader → Blender nodes.

For each material, the master's compiled light + base-pass pixel shaders (data/shaders_<game>.json, packed by
tools/shader-survey/pack_shaders.py) are translated by dxir into a scalar expression graph with the material
instance's parameters folded in, and emitted as a node group "ME Shader · <material>":

  inputs : one float per texture channel the shader reads at the mesh UV ("Diffuse_Map.r" ...), already
           converted to what the GPU sees (sRGB-decoded where the game samples sRGB, raw otherwise)
  inside : tangent frame (from Normal Map nodes), key light / sky / ambient from the 'ME Lighting Rig',
           camera vector, the shader's arithmetic, images for tiled or derived-UV samples,
           cube-map samples approximated by the rig's sky gradient
  output : Shader (emission of light pass + base pass; transparent where the shader discards), Colour

The material wiring (paint stack / original images → group inputs) is done by attach().
"""
import json
import re
from functools import lru_cache
from pathlib import Path

import bpy

from . import dxir, imaging, lighting

DATA = Path(__file__).parent / "data"
SRGB_TO_LINEAR = "ME sRGB to Linear"
# Formats the GPU samples with sRGB decoding when the texture's SRGB flag is set (BC4/BC5/G8/V8U8 have no
# sRGB variant and are always sampled linearly).
SRGB_FORMATS = {"PF_DXT1", "PF_DXT3", "PF_DXT5", "PF_A8R8G8B8", "PF_BC7", "PF_A1R5G5B5", "PF_R8G8B8A8"}
DIFFUSE_ROLES = ("diffuse", "diffuse(ambient)", "diffuse-gray(tinted)")


@lru_cache(None)
def packs(game):
    p = DATA / f"shaders_{game}.json"
    return json.loads(p.read_text()) if p.exists() else {}


@lru_cache(None)
def _packs_lower(game):
    return {k.lower(): v for k, v in packs(game).items()}


def find_pack(game, master):
    """Master names differ in case between packages (biog_hmm_hgr_shp_r vs BIOG_HMM_HGR_SHP_R)."""
    if not master:
        return None
    return packs(game).get(master) or _packs_lower(game).get(master.lower())


def decoded(tex):
    return bool(tex.get("srgb", True)) and (tex.get("format") or "") in SRGB_FORMATS


# ------------------------------------------------------------------ helpers
def _iface(tree, name, kind, in_out):
    return tree.interface.new_socket(name, in_out=in_out, socket_type=kind)


def ensure_srgb_group():
    ng = bpy.data.node_groups.get(SRGB_TO_LINEAR)
    if ng:
        return ng
    ng = bpy.data.node_groups.new(SRGB_TO_LINEAR, "ShaderNodeTree")
    _iface(ng, "Value", "NodeSocketFloat", "INPUT")
    _iface(ng, "Value", "NodeSocketFloat", "OUTPUT")
    n = ng.nodes
    gi, go = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    lo = n.new("ShaderNodeMath"); lo.operation = "DIVIDE"; lo.inputs[1].default_value = 12.92
    a = n.new("ShaderNodeMath"); a.operation = "MULTIPLY_ADD"
    a.inputs[1].default_value = 1 / 1.055; a.inputs[2].default_value = 0.055 / 1.055
    hi = n.new("ShaderNodeMath"); hi.operation = "POWER"; hi.inputs[1].default_value = 2.4
    c = n.new("ShaderNodeMath"); c.operation = "LESS_THAN"; c.inputs[1].default_value = 0.04045
    mx = n.new("ShaderNodeMix"); mx.data_type = "FLOAT"
    L = ng.links.new
    L(gi.outputs[0], lo.inputs[0]); L(gi.outputs[0], a.inputs[0]); L(a.outputs[0], hi.inputs[0])
    L(gi.outputs[0], c.inputs[0])
    L(c.outputs[0], mx.inputs[0]); L(hi.outputs[0], mx.inputs[2]); L(lo.outputs[0], mx.inputs[3])
    L(mx.outputs[0], go.inputs[0])
    for i, nd in enumerate((gi, lo, a, hi, c, mx, go)):
        nd.location = (i * 180, 0)
    return ng


class _Emitter:
    """Writes IR values into a node tree as Math/Mix nodes."""

    MATH = {"add": "ADD", "mul": "MULTIPLY", "div": "DIVIDE", "min": "MINIMUM", "max": "MAXIMUM",
            "rsq": "INVERSE_SQRT", "sqrt": "SQRT", "frc": "FRACT", "floor": "FLOOR", "ceil": "CEIL",
            "trunc": "TRUNC", "round": "ROUND", "abs": "ABSOLUTE", "sin": "SINE", "cos": "COSINE",
            "lt": "LESS_THAN", "and_b": "MULTIPLY", "or_b": "MAXIMUM"}

    def __init__(self, tree, ir, inputs, tex):
        self.t = tree
        self.ir = ir
        self.inputs = inputs           # name -> socket
        self.tex = tex                 # (ref, node args) -> [4 sockets]
        self.cache = {}
        self.depth = {}
        self.count = 0

    def _node(self, kind, depth):
        n = self.t.nodes.new(kind)
        n.location = (depth * 170, -(self.count % 60) * 30)
        n.hide = True
        self.count += 1
        return n

    def _set(self, sock, v, depth):
        if isinstance(v, dxir.Ref):
            out, d = self.value(v)
            self.t.links.new(out, sock)
            return d
        sock.default_value = float(v) if abs(float(v)) < 3.0e38 else (3.0e38 if v > 0 else -3.0e38)
        return 0

    def value(self, ref):
        """→ (output socket, depth)."""
        i = int(ref)
        if i in self.cache:
            return self.cache[i]
        op, args = self.ir.nodes[i]
        if op == "in":
            res = (self.inputs(args[0]), 1)
        elif op == "texc":
            socks, d = self.tex(int(args[0]), self.ir.nodes[int(args[0])][1], self)
            res = (socks[args[1]], d)
        elif op == "sel":
            d = 1 + max(self._dep(a) for a in args)
            n = self._node("ShaderNodeMix", d)
            n.data_type = "FLOAT"
            n.clamp_factor = True
            self._set(n.inputs[0], args[0], d)
            self._set(n.inputs[2], args[2], d)      # A = false
            self._set(n.inputs[3], args[1], d)      # B = true
            res = (n.outputs[0], d)
        else:
            d = 1 + max([self._dep(a) for a in args] or [0])
            n = self._node("ShaderNodeMath", d)
            if op in self.MATH:
                n.operation = self.MATH[op]
                for k, a in enumerate(args):
                    self._set(n.inputs[k], a, d)
            elif op == "sat":
                n.operation = "ADD"
                n.use_clamp = True
                self._set(n.inputs[0], args[0], d)
                n.inputs[1].default_value = 0.0
            elif op == "log2":
                n.operation = "LOGARITHM"
                self._set(n.inputs[0], args[0], d)
                n.inputs[1].default_value = 2.0
            elif op == "exp2":
                n.operation = "POWER"
                n.inputs[0].default_value = 2.0
                self._set(n.inputs[1], args[0], d)
            elif op == "rcp":
                n.operation = "DIVIDE"
                n.inputs[0].default_value = 1.0
                self._set(n.inputs[1], args[0], d)
            elif op == "not":
                n.operation = "SUBTRACT"
                n.inputs[0].default_value = 1.0
                self._set(n.inputs[1], args[0], d)
            elif op == "eq":
                n.operation = "COMPARE"
                self._set(n.inputs[0], args[0], d)
                self._set(n.inputs[1], args[1], d)
                n.inputs[2].default_value = 0.0
            elif op == "ne0":
                n.operation = "GREATER_THAN"
                ab = self._node("ShaderNodeMath", d)
                ab.operation = "ABSOLUTE"
                self._set(ab.inputs[0], args[0], d)
                self.t.links.new(ab.outputs[0], n.inputs[0])
                n.inputs[1].default_value = 0.0
            else:
                raise dxir.Unsupported(op)
            res = (n.outputs[0], d)
        self.cache[i] = res
        return res

    def _dep(self, a):
        return self.value(a)[1] if isinstance(a, dxir.Ref) else 0

    def socket(self, v, depth_hint=0):
        """IR value → socket (constants become Value nodes)."""
        if isinstance(v, dxir.Ref):
            return self.value(v)[0]
        n = self._node("ShaderNodeValue", 0)
        n.outputs[0].default_value = float(v)
        return n.outputs[0]


# ------------------------------------------------------------------ group generation
def _frame_nodes(tree, rig):
    """Tangent frame + light/camera/sky vectors in the game's tangent space (X = tangent, Y = -bitangent,
    because UE3 normal maps are DirectX/green-down, Z = normal)."""
    N = tree.nodes
    L = tree.links.new
    basis = {}
    for key, col in (("T", (1.0, 0.5, 0.5, 1.0)), ("B", (0.5, 1.0, 0.5, 1.0)), ("N", (0.5, 0.5, 1.0, 1.0))):
        nm = N.new("ShaderNodeNormalMap")
        nm.inputs["Color"].default_value = col
        nm.location = (-900, {"T": 0, "B": -150, "N": -300}[key])
        basis[key] = nm.outputs[0]
    negb = N.new("ShaderNodeVectorMath"); negb.operation = "SCALE"; negb.inputs[3].default_value = -1.0
    L(basis["B"], negb.inputs[0])
    frame = (basis["T"], negb.outputs[0], basis["N"])
    geo = N.new("ShaderNodeNewGeometry")
    geo.location = (-900, -450)
    key_dir = N.new("ShaderNodeVectorMath"); key_dir.operation = "NORMALIZE"
    L(rig.outputs["Key Direction"], key_dir.inputs[0])
    up = N.new("ShaderNodeCombineXYZ"); up.inputs[2].default_value = 1.0
    world = {"L": key_dir.outputs[0], "V": geo.outputs["Incoming"], "Sky": up.outputs[0]}
    cache = {}

    def lane(vec, i):
        k = (vec, i)
        if k not in cache:
            if vec in world:
                d = N.new("ShaderNodeVectorMath"); d.operation = "DOT_PRODUCT"
                L(world[vec], d.inputs[0]); L(frame[i], d.inputs[1])
                cache[k] = d.outputs["Value"]
            else:   # Tw / Nw: world-space tangent / normal
                src = basis["T"] if vec == "Tw" else basis["N"]
                sep = cache.get((vec, "sep"))
                if sep is None:
                    sep = N.new("ShaderNodeSeparateXYZ"); L(src, sep.inputs[0]); cache[(vec, "sep")] = sep
                cache[k] = sep.outputs[i]
        return cache[k]

    def nsign():
        if "nsign" not in cache:
            cr = N.new("ShaderNodeVectorMath"); cr.operation = "CROSS_PRODUCT"
            L(basis["N"], cr.inputs[0]); L(basis["T"], cr.inputs[1])
            d = N.new("ShaderNodeVectorMath"); d.operation = "DOT_PRODUCT"
            L(cr.outputs[0], d.inputs[0]); L(negb.outputs[0], d.inputs[1])
            cache["nsign"] = d.outputs["Value"]
        return cache["nsign"]
    return lane, nsign


def _group_name(mat_name):
    """Unique group name within Blender's 63-byte limit (truncating could make two materials share a group)."""
    name = f"ME Shader · {mat_name}"
    if len(name.encode()) <= 63:
        return name
    import hashlib
    h = hashlib.sha1(mat_name.encode()).hexdigest()[:6]
    tail = mat_name.encode()[-(63 - len("ME Shader · …#".encode()) - 6):].decode(errors="ignore")
    return f"ME Shader · …{tail}#{h}"


def generate(mat, game, slot, texture_files):
    """Build (or rebuild) the material's 'ME Shader' group. texture_files: param → (path, tex info).
    Returns (group tree, [direct inputs "<param>.<c>"]) or raises dxir.Unsupported / KeyError."""
    pack = find_pack(game, slot.get("master"))
    if not pack:
        raise KeyError(f"no compiled shader for {slot.get('master')}")
    b = dxir.Binding(pack, slot.get("scalars", {}), slot.get("vectors", {}))
    name = _group_name(mat.name)
    ng = bpy.data.node_groups.get(name)
    if ng:
        bpy.data.node_groups.remove(ng)
    ng = bpy.data.node_groups.new(name, "ShaderNodeTree")
    _iface(ng, "Shader", "NodeSocketShader", "OUTPUT")
    _iface(ng, "Colour", "NodeSocketColor", "OUTPUT")
    gi = ng.nodes.new("NodeGroupInput"); gi.location = (-1300, 0)
    go = ng.nodes.new("NodeGroupOutput")
    rig = ng.nodes.new("ShaderNodeGroup"); rig.node_tree = bpy.data.node_groups[lighting.RIG_GROUP]
    rig.location = (-1100, 300)
    rig_sep = {}
    lane, nsign = _frame_nodes(ng, rig)
    uvn = ng.nodes.new("ShaderNodeUVMap"); uvn.location = (-1100, -600)
    uvsep = ng.nodes.new("ShaderNodeSeparateXYZ"); ng.links.new(uvn.outputs[0], uvsep.inputs[0])
    vflip = ng.nodes.new("ShaderNodeMath"); vflip.operation = "SUBTRACT"; vflip.inputs[0].default_value = 1.0
    ng.links.new(uvsep.outputs[1], vflip.inputs[1])
    uv_ref = {"uv.x": uvsep.outputs[0], "uv.y": vflip.outputs[0]}
    in_x, in_y = b.ir.op("in", "uv.x"), b.ir.op("in", "uv.y")

    def rig_lane(pre, i):
        k = (pre, i)
        if k not in rig_sep:
            sock = rig.outputs[{"Key": "Key Colour", "Upper": "Upper Sky", "Lower": "Lower Sky",
                                "Ambient": "Ambient"}[pre]]
            s = ng.nodes.new("ShaderNodeSeparateColor"); ng.links.new(sock, s.inputs[0])
            for j in range(3):
                rig_sep[(pre, j)] = s.outputs[j]
        return rig_sep[k]

    def inputs(nm):
        if nm in uv_ref:
            return uv_ref[nm]
        if nm == "Nsign":
            return nsign()
        pre, ln = nm.split(".")
        i = "xyzw".index(ln)
        if pre in ("Key", "Upper", "Lower", "Ambient"):
            return rig_lane(pre, i)
        return lane(pre, i)

    direct = []
    tex_cache = {}

    def tex(tid, args, em):
        if tid in tex_cache:
            return tex_cache[tid]
        tname, kind, x, y, z = args
        if kind == "cube":
            # environment cube map → the rig's sky gradient along the lookup direction
            vec = ng.nodes.new("ShaderNodeCombineXYZ")
            for k, v in enumerate((x, y, z)):
                if isinstance(v, dxir.Ref):
                    ng.links.new(em.value(v)[0], vec.inputs[k])
                else:
                    vec.inputs[k].default_value = float(v)
            nrm = ng.nodes.new("ShaderNodeVectorMath"); nrm.operation = "NORMALIZE"
            ng.links.new(vec.outputs[0], nrm.inputs[0])
            sep = ng.nodes.new("ShaderNodeSeparateXYZ"); ng.links.new(nrm.outputs[0], sep.inputs[0])
            t = ng.nodes.new("ShaderNodeMath"); t.operation = "MULTIPLY_ADD"
            t.inputs[1].default_value = 0.5; t.inputs[2].default_value = 0.5
            ng.links.new(sep.outputs[2], t.inputs[0])
            mix = ng.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"
            ng.links.new(t.outputs[0], mix.inputs[0])
            ng.links.new(rig.outputs["Lower Sky"], mix.inputs[6]); ng.links.new(rig.outputs["Upper Sky"], mix.inputs[7])
            s = ng.nodes.new("ShaderNodeSeparateColor"); ng.links.new(mix.outputs[2], s.inputs[0])
            one = ng.nodes.new("ShaderNodeValue"); one.outputs[0].default_value = 1.0
            res = ([s.outputs[0], s.outputs[1], s.outputs[2], one.outputs[0]], 2)
        elif x is in_x and y is in_y and tname in texture_files:
            class Lazy:                      # group inputs only for the channels the shader reads
                def __getitem__(self, k):
                    key = f"{tname}.{'rgba'[k]}"
                    if key not in direct:
                        _iface(ng, key, "NodeSocketFloat", "INPUT")
                        direct.append(key)
                    return gi.outputs[key]
            res = (Lazy(), 1)
        elif tname in texture_files:
            # sampled at derived coordinates (tiling detail, panning...): original image inside the group
            path, info = texture_files[tname]
            img = imaging.load_packed(path, "sRGB" if decoded(info) else "Non-Color")
            node = ng.nodes.new("ShaderNodeTexImage"); node.image = img
            node.interpolation = "Linear"
            vec = ng.nodes.new("ShaderNodeCombineXYZ")
            for k, v in enumerate((x, y)):
                sock = em.value(v)[0] if isinstance(v, dxir.Ref) else None
                if k == 1:
                    flip = ng.nodes.new("ShaderNodeMath"); flip.operation = "SUBTRACT"
                    flip.inputs[0].default_value = 1.0
                    if sock:
                        ng.links.new(sock, flip.inputs[1])
                    else:
                        flip.inputs[1].default_value = float(v)
                    ng.links.new(flip.outputs[0], vec.inputs[1])
                elif sock:
                    ng.links.new(sock, vec.inputs[0])
                else:
                    vec.inputs[0].default_value = float(v)
            ng.links.new(vec.outputs[0], node.inputs[0])
            s = ng.nodes.new("ShaderNodeSeparateColor"); ng.links.new(node.outputs["Color"], s.inputs[0])
            res = ([s.outputs[0], s.outputs[1], s.outputs[2], node.outputs["Alpha"]], 2)
        else:
            # texture we don't have (engine default): neutral grey, flat normal, opaque
            vals = (0.5, 0.5, 1.0, 1.0)
            socks = []
            for v in vals:
                n = ng.nodes.new("ShaderNodeValue"); n.outputs[0].default_value = v
                socks.append(n.outputs[0])
            res = (socks, 1)
        tex_cache[tid] = res
        return res

    em = _Emitter(ng, b.ir, inputs, tex)
    rgb = [0.0, 0.0, 0.0]
    for p in ("light", "base"):
        if p in b.out:
            rgb = [b.ir.add(a, c) if not (isinstance(a, float) and isinstance(c, float)) else a + c
                   for a, c in zip(rgb, b.out[p]["rgb"])]
    discard = b.out.get("base", b.out.get("light", {})).get("discard", 0.0)
    col = ng.nodes.new("ShaderNodeCombineColor")
    for k, v in enumerate(rgb):
        if isinstance(v, dxir.Ref):
            ng.links.new(em.value(v)[0], col.inputs[k])
        else:
            col.inputs[k].default_value = float(v)
    emis = ng.nodes.new("ShaderNodeEmission")
    ng.links.new(col.outputs[0], emis.inputs["Color"])
    trans = ng.nodes.new("ShaderNodeBsdfTransparent")
    mix = ng.nodes.new("ShaderNodeMixShader")
    if isinstance(discard, dxir.Ref):
        ng.links.new(em.value(discard)[0], mix.inputs[0])       # 1 = discarded → transparent (B)
        ng.links.new(emis.outputs[0], mix.inputs[1])
        ng.links.new(trans.outputs[0], mix.inputs[2])
    else:
        mix.inputs[0].default_value = 0.0
        ng.links.new(emis.outputs[0], mix.inputs[1])
        ng.links.new(trans.outputs[0], mix.inputs[2])
    ng.links.new(mix.outputs[0], go.inputs["Shader"])
    ng.links.new(col.outputs[0], go.inputs["Colour"])
    x = max((n.location.x for n in ng.nodes), default=0) + 300
    for k, n in enumerate((col, emis, trans, mix, go)):
        n.location = (x + 200 * k, 0)
    ng["me_tk_unknown"] = sorted(b.unknown)
    ng["me_tk_nodes"] = len(ng.nodes)
    return ng, direct


# ------------------------------------------------------------------ material wiring
def _tangent_lanes(tree, normal_sock, cache):
    """World-space normal (Ucupaint 'Normal' output) → game normal-map texel lanes (x, y, z)*0.5+0.5."""
    if "n_ts" in cache:
        return cache["n_ts"]
    N = tree.nodes
    L = tree.links.new
    outs = []
    basis = []
    for col in ((1.0, 0.5, 0.5, 1.0), (0.5, 1.0, 0.5, 1.0), (0.5, 0.5, 1.0, 1.0)):
        nm = N.new("ShaderNodeNormalMap"); nm.inputs["Color"].default_value = col
        basis.append(nm.outputs[0])
    for i, bsock in enumerate(basis):
        d = N.new("ShaderNodeVectorMath"); d.operation = "DOT_PRODUCT"
        L(normal_sock, d.inputs[0]); L(bsock, d.inputs[1])
        m = N.new("ShaderNodeMath"); m.operation = "MULTIPLY_ADD"
        m.inputs[1].default_value = -0.5 if i == 1 else 0.5     # game Y = -bitangent
        m.inputs[2].default_value = 0.5
        L(d.outputs["Value"], m.inputs[0])
        outs.append(m.outputs[0])
    cache["n_ts"] = outs
    return outs


def attach(mat, plan, slot, game, export_dir, paint_node=None):
    """Generate the material's game shader and make it the material's surface. Returns the group node."""
    tree = mat.node_tree
    export_dir = Path(export_dir)
    tex_by_param = {t["param"]: t for t in plan["textures"]}
    files = {}
    for param, info in slot.get("textures", {}).items():
        if info.get("file") and (export_dir / info["file"]).exists():
            files[param] = (export_dir / info["file"], info)
    ng, direct = generate(mat, game, slot, files)
    old = tree.nodes.get("ME Shader")
    if old:
        tree.nodes.remove(old)
    gnode = tree.nodes.new("ShaderNodeGroup")
    gnode.node_tree = ng
    gnode.name = "ME Shader"
    gnode.label = "ME Shader (game)"
    gnode.location = (500, -400)
    srgb = ensure_srgb_group()
    images, seps, cache = {}, {}, {}
    painted = {t["param"] for t in plan["textures"] if t["groups"] and not t["shared"]} \
        if plan.get("paintable") and paint_node else set()

    def image_lane(param, c):
        path, info = files[param]
        if param not in images:
            img = imaging.load(path, "sRGB" if decoded(info) else "Non-Color")
            n = tree.nodes.new("ShaderNodeTexImage"); n.image = img
            n.location = (100, -700 - 300 * len(images)); n.hide = True
            s = tree.nodes.new("ShaderNodeSeparateColor"); tree.links.new(n.outputs["Color"], s.inputs[0])
            s.location = (300, n.location.y); s.hide = True
            images[param] = (n, s, img.colorspace_settings.name != "Non-Color")
        n, s, lin = images[param]
        if c == "a":
            if (param, "a") not in images:
                a = tree.nodes.new("ShaderNodeTexImage"); a.image = imaging.load_packed(path)
                a.location = (100, n.location.y - 40); a.hide = True
                images[(param, "a")] = a
            return images[(param, "a")].outputs["Alpha"], True
        return s.outputs["rgb".index(c)], lin

    def sep_of(sock):
        k = sock.path_from_id() if hasattr(sock, "path_from_id") else id(sock)
        if k not in seps:
            s = tree.nodes.new("ShaderNodeSeparateColor"); s.hide = True
            s.location = (300, -400 - 40 * len(seps))
            tree.links.new(sock, s.inputs[0])
            seps[k] = s
        return seps[k]

    for key in direct:
        param, c = key.rsplit(".", 1)
        info = files[param][1]
        sock, linear = None, False
        t = tex_by_param.get(param)
        if param in painted and t:
            for g in t["groups"]:
                if c not in g["src"] and not (g["kind"] == "NORMAL" and c in "rgb"):
                    continue
                out = paint_node.outputs.get(g["channel"])
                if out is None:
                    break
                if g["kind"] == "RGB":
                    sock = sep_of(out).outputs["rgb".index(c)]
                    linear = g["role"] in DIFFUSE_ROLES
                elif g["kind"] == "VALUE":
                    sock = out
                elif g["kind"] == "NORMAL":
                    if c == "b" and "b" not in g["src"]:
                        break     # z is rebuilt by the shader; the stored blue comes from the original
                    sock = _tangent_lanes(tree, out, cache)["rgb".index(c)]
                break
        if sock is None:
            sock, linear = image_lane(param, c)
        if c != "a" and decoded(info) and not linear:
            conv = tree.nodes.new("ShaderNodeGroup"); conv.node_tree = srgb; conv.hide = True
            conv.location = (350, -400 - 40 * len(cache))
            cache[id(conv)] = conv
            tree.links.new(sock, conv.inputs[0])
            sock = conv.outputs[0]
        # (linear but not decoded can't happen: only diffuse groups load as sRGB and those are DXT)
        tree.links.new(sock, gnode.inputs[key])

    out = next((n for n in tree.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if out:
        tree.links.new(gnode.outputs["Shader"], out.inputs["Surface"])
    mat["me_tk_shader"] = ng.name
    return gnode
