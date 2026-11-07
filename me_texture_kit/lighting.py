"""Game lighting rig + 'ME Game Preview' shader.

The model follows the LE character shaders decoded in tools/shader-survey:
  per light : wrap diffuse  saturate((N.L + w) / (1 + w)),  w = (1 - WrapMask) * SkinLightScattering
              Phong highlight  pow(saturate(R.L), Gloss * GlossScale) * Highlight
  base pass : two-colour sky  UpperSky * t^2 + LowerSky * (1-t)^2,  t = N.up * 0.5 + 0.5,  plus ambient
              cubemap reflection (approximated by the sky gradient along R) * ReflectionMask, glow.
"""
import bpy
from mathutils import Vector

RIG_GROUP = "ME Lighting Rig"
PREVIEW_GROUP = "ME Game Preview"
KEY_OBJECT = "ME Key Light"


class _B:
    """Tiny node-graph builder."""

    def __init__(self, tree):
        self.t = tree
        self.x = 0

    def node(self, kind, **props):
        n = self.t.nodes.new(kind)
        n.location = (self.x, 0)
        self.x += 40
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def link(self, a, b):
        self.t.links.new(a, b)

    def _in(self, sock, val):
        if isinstance(val, (int, float)) and not hasattr(val, "node"):
            if sock.type in ("VECTOR", "RGBA"):
                sock.default_value = (val, val, val) + ((1.0,) if len(sock.default_value) == 4 else ())
            else:
                sock.default_value = val
        elif isinstance(val, (tuple, list)):
            sock.default_value = val
        else:
            self.link(val, sock)

    def math(self, op, a, b=None, clamp=False):
        n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        self._in(n.inputs[0], a)
        if b is not None:
            self._in(n.inputs[1], b)
        return n.outputs[0]

    def vmath(self, op, a, b=None, out=0):
        n = self.node("ShaderNodeVectorMath", operation=op)
        self._in(n.inputs[0], a)
        if b is not None:
            self._in(n.inputs[1], b)
        return n.outputs[out]

    def mix(self, a, b, fac, mode="MIX", data="RGBA"):
        n = self.node("ShaderNodeMix", data_type=data, blend_type=mode)
        idx = {"RGBA": (6, 7), "VECTOR": (4, 5), "FLOAT": (2, 3)}[data]
        self._in(n.inputs[0], fac)
        self._in(n.inputs[idx[0]], a)
        self._in(n.inputs[idx[1]], b)
        return n.outputs[{"RGBA": 2, "VECTOR": 1, "FLOAT": 0}[data]]


def _socket(tree, name, kind, in_out, default=None):
    s = tree.interface.new_socket(name, in_out=in_out, socket_type=kind)
    if default is not None and hasattr(s, "default_value"):
        s.default_value = default
    return s


# ------------------------------------------------------------------ rig
def ensure_key_object(scene):
    ob = bpy.data.objects.get(KEY_OBJECT)
    if ob is None:
        ob = bpy.data.objects.new(KEY_OBJECT, None)
        ob.empty_display_type = "SINGLE_ARROW"
        ob.empty_display_size = 0.6
        ob.location = (0.0, -1.2, 2.2)
        ob.rotation_euler = (0.95, 0.0, 0.35)    # key from above-front, slightly to the side
        scene.collection.objects.link(ob)
    return ob


def ensure_rig(scene):
    ng = bpy.data.node_groups.get(RIG_GROUP)
    key = ensure_key_object(scene)
    if ng is None:
        ng = bpy.data.node_groups.new(RIG_GROUP, "ShaderNodeTree")
        for name, kind in (("Key Direction", "NodeSocketVector"), ("Key Colour", "NodeSocketColor"),
                           ("Upper Sky", "NodeSocketColor"), ("Lower Sky", "NodeSocketColor"),
                           ("Ambient", "NodeSocketColor")):
            _socket(ng, name, kind, "OUTPUT")
        out = ng.nodes.new("NodeGroupOutput")
        out.location = (400, 0)
        comb = ng.nodes.new("ShaderNodeCombineXYZ")
        comb.name = "KeyDir"
        ng.links.new(comb.outputs[0], out.inputs["Key Direction"])
        for i, nm in enumerate(("Key Colour", "Upper Sky", "Lower Sky", "Ambient")):
            rgb = ng.nodes.new("ShaderNodeRGB")
            rgb.name = nm
            rgb.location = (0, -150 * (i + 1))
            ng.links.new(rgb.outputs[0], out.inputs[nm])
    apply_rig_settings(scene)
    sync_key_direction(scene)
    return ng


def sync_key_direction(scene=None):
    """Copy the key arrow's +Z axis into the rig (a handler keeps it live; drivers proved unreliable)."""
    ng = bpy.data.node_groups.get(RIG_GROUP)
    ob = bpy.data.objects.get(KEY_OBJECT)
    if not ng or not ob:
        return
    comb = ng.nodes.get("KeyDir")
    if comb is None:
        return
    z = ob.matrix_world.to_3x3().col[2].normalized()
    for i in range(3):
        if abs(comb.inputs[i].default_value - z[i]) > 1e-5:
            comb.inputs[i].default_value = z[i]


@bpy.app.handlers.persistent
def _on_depsgraph(scene, depsgraph=None):
    for upd in (depsgraph.updates if depsgraph else ()):
        if isinstance(upd.id, bpy.types.Object) and upd.id.name == KEY_OBJECT and upd.is_updated_transform:
            sync_key_direction(scene)
            break


def apply_rig_settings(scene):
    ng = bpy.data.node_groups.get(RIG_GROUP)
    if not ng:
        return
    s = scene.me_tk
    def put(name, col, mul=1.0):
        n = ng.nodes.get(name)
        if n:
            n.outputs[0].default_value = (col[0] * mul, col[1] * mul, col[2] * mul, 1.0)
    put("Key Colour", s.key_colour, s.key_strength)
    put("Upper Sky", s.upper_sky)
    put("Lower Sky", s.lower_sky)
    put("Ambient", s.ambient)


# ------------------------------------------------------------------ preview group
def ensure_preview_group():
    ng = bpy.data.node_groups.get(PREVIEW_GROUP)
    if ng:
        return ng
    ng = bpy.data.node_groups.new(PREVIEW_GROUP, "ShaderNodeTree")
    ins = [("Colour", "NodeSocketColor", (0.5, 0.5, 0.5, 1)), ("Wrap", "NodeSocketFloat", 1.0),
           ("Highlight", "NodeSocketColor", (0, 0, 0, 1)), ("Gloss", "NodeSocketFloat", 0.3),
           ("Reflection", "NodeSocketFloat", 0.0), ("Glow", "NodeSocketFloat", 0.0),
           ("Opacity", "NodeSocketFloat", 1.0), ("Normal", "NodeSocketVector", (0, 0, 1)),
           ("Use Normal", "NodeSocketFloat", 0.0),
           ("Gloss Scale", "NodeSocketFloat", 100.0), ("Highlight Scale", "NodeSocketFloat", 1.0),
           ("Glow Scale", "NodeSocketFloat", 1.0), ("Reflection Strength", "NodeSocketFloat", 0.5),
           ("Scatter", "NodeSocketColor", (0, 0, 0, 1)), ("Lighting Only", "NodeSocketFloat", 0.0)]
    for name, kind, dflt in ins:
        _socket(ng, name, kind, "INPUT", dflt)
    _socket(ng, "Shader", "NodeSocketShader", "OUTPUT")
    _socket(ng, "Lighting", "NodeSocketColor", "OUTPUT")
    b = _B(ng)
    gi = b.node("NodeGroupInput")
    go = b.node("NodeGroupOutput")
    rig = b.node("ShaderNodeGroup")
    rig.node_tree = bpy.data.node_groups[RIG_GROUP]
    geo = b.node("ShaderNodeNewGeometry")
    I = gi.outputs

    # Normal: painted normal if connected (Use Normal = 1), else the surface normal
    N = b.vmath("NORMALIZE", b.mix(geo.outputs["Normal"], I["Normal"], I["Use Normal"], data="VECTOR"))
    V = b.vmath("NORMALIZE", geo.outputs["Incoming"])
    L = b.vmath("NORMALIZE", rig.outputs["Key Direction"])
    ndl = b.vmath("DOT_PRODUCT", N, L, out=1)

    # wrap diffuse, per colour channel
    w = b.vmath("MULTIPLY", I["Scatter"], b.math("SUBTRACT", 1.0, I["Wrap"]))
    num = b.vmath("ADD", w, ndl)
    den = b.vmath("ADD", w, 1.0)
    shade = b.vmath("MINIMUM", b.vmath("MAXIMUM", b.vmath("DIVIDE", num, den), 0.0), 1.0)
    key = b.vmath("MULTIPLY", shade, rig.outputs["Key Colour"])

    # sky
    t = b.math("MULTIPLY_ADD", b.vmath("DOT_PRODUCT", N, (0.0, 0.0, 1.0), out=1), 0.5, )
    ng.nodes[-1].inputs[2].default_value = 0.5
    t2 = b.math("POWER", t, 2.0)
    u2 = b.math("POWER", b.math("SUBTRACT", 1.0, t), 2.0)
    sky = b.vmath("ADD", b.vmath("SCALE", rig.outputs["Upper Sky"], None), b.vmath("SCALE", rig.outputs["Lower Sky"], None))
    # SCALE uses the 'Scale' input (index 3)
    sky_nodes = [n for n in ng.nodes if n.type == "VECT_MATH" and n.operation == "SCALE"][-2:]
    b.link(t2, sky_nodes[0].inputs[3])
    b.link(u2, sky_nodes[1].inputs[3])
    light = b.vmath("ADD", b.vmath("ADD", key, sky), rig.outputs["Ambient"])

    # highlight (Phong): R = reflect(-V, N)
    R = b.vmath("REFLECT", b.vmath("SCALE", V, None), N)
    neg = [n for n in ng.nodes if n.type == "VECT_MATH" and n.operation == "SCALE"][-1]
    neg.inputs[3].default_value = -1.0
    rl = b.math("MAXIMUM", b.vmath("DOT_PRODUCT", R, L, out=1), 0.0001)
    power = b.math("MAXIMUM", b.math("MULTIPLY", I["Gloss"], I["Gloss Scale"]), 1.0)
    lobe = b.math("POWER", rl, power)
    lit_side = b.math("GREATER_THAN", ndl, 0.0)
    spec = b.vmath("MULTIPLY", b.vmath("MULTIPLY", I["Highlight"], rig.outputs["Key Colour"]),
                   b.math("MULTIPLY", b.math("MULTIPLY", lobe, lit_side), I["Highlight Scale"]))

    # reflection: sky gradient along R
    rz = b.math("MULTIPLY_ADD", b.vmath("DOT_PRODUCT", R, (0.0, 0.0, 1.0), out=1), 0.5)
    ng.nodes[-1].inputs[2].default_value = 0.5
    env = b.mix(rig.outputs["Lower Sky"], rig.outputs["Upper Sky"], rz)
    refl = b.vmath("MULTIPLY", env, b.math("MULTIPLY", I["Reflection"], I["Reflection Strength"]))

    glow = b.vmath("MULTIPLY", I["Colour"], b.math("MULTIPLY", I["Glow"], I["Glow Scale"]))
    lit = b.vmath("MULTIPLY", I["Colour"], light)
    total = b.vmath("ADD", b.vmath("ADD", b.vmath("ADD", lit, spec), refl), glow)
    final = b.mix(total, light, I["Lighting Only"], data="VECTOR")

    em = b.node("ShaderNodeEmission")
    b.link(final, em.inputs["Color"])
    tr = b.node("ShaderNodeBsdfTransparent")
    ms = b.node("ShaderNodeMixShader")
    b.link(I["Opacity"], ms.inputs[0])
    b.link(tr.outputs[0], ms.inputs[1])
    b.link(em.outputs[0], ms.inputs[2])
    b.link(ms.outputs[0], go.inputs["Shader"])
    b.link(light, go.inputs["Lighting"])
    return ng
