"""Cycles bakes: world normals (fit), baked lighting layer, and channel export to game textures."""
import json
import math
from contextlib import contextmanager
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import imaging, layouts, lighting


# ------------------------------------------------------------------ bake plumbing
@contextmanager
def cycles_bake(scene, samples=1):
    r = scene.render
    saved = (r.engine, scene.cycles.samples if hasattr(scene, "cycles") else None)
    r.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.render.bake.margin = 8
    try:
        yield
    finally:
        r.engine = saved[0]
        if saved[1] is not None:
            scene.cycles.samples = saved[1]


def objects_using(mat):
    return [o for o in bpy.context.scene.objects if o.type == "MESH" and mat.name in [m.name for m in o.data.materials if m]]


@contextmanager
def temp_output(mat, socket_fn, kind="EMIT"):
    """Temporarily route `socket_fn(tree)` to the material output (Emission, or a BSDF normal)."""
    tree = mat.node_tree
    out = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output)
    old = [l.from_socket for l in out.inputs["Surface"].links]
    tmp = []
    if kind == "EMIT":
        em = tree.nodes.new("ShaderNodeEmission")
        tmp.append(em)
        tree.links.new(socket_fn(tree), em.inputs["Color"])
        tree.links.new(em.outputs[0], out.inputs["Surface"])
    else:  # NORMAL: diffuse BSDF whose normal is the given vector
        bsdf = tree.nodes.new("ShaderNodeBsdfDiffuse")
        tmp.append(bsdf)
        s = socket_fn(tree)
        if s is not None:
            tree.links.new(s, bsdf.inputs["Normal"])
        tree.links.new(bsdf.outputs[0], out.inputs["Surface"])
    try:
        yield
    finally:
        for n in tmp:
            tree.nodes.remove(n)
        for s in old:
            tree.links.new(s, out.inputs["Surface"])


def bake_image(mat, img, bake_type, socket_fn, normal_space="TANGENT", clear=True, margin=8):
    """Bake one material's objects into `img`. bake_type EMIT or NORMAL."""
    scene = bpy.context.scene
    objs = objects_using(mat)
    if not objs:
        raise RuntimeError(f"no object uses {mat.name}")
    tree = mat.node_tree
    target = tree.nodes.new("ShaderNodeTexImage")
    target.image = img
    # other materials on the same objects need an active image too, or Cycles refuses; give them a dummy
    dummies = []
    dummy_img = bpy.data.images.get("__me_tk_dummy") or bpy.data.images.new("__me_tk_dummy", 8, 8)
    for o in objs:
        for m in o.data.materials:
            if m and m != mat and m.node_tree:
                d = m.node_tree.nodes.new("ShaderNodeTexImage")
                d.image = dummy_img
                m.node_tree.nodes.active = d
                dummies.append((m, d))
    tree.nodes.active = target
    lighting.sync_key_direction(scene)
    view = bpy.context.view_layer
    hidden = [o for o in objs if o.hide_get() or o.hide_viewport]
    for o in hidden:                       # Cycles cannot bake hidden objects
        o.hide_set(False)
        o.hide_viewport = False
    for o in view.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    view.objects.active = objs[0]
    try:
        with cycles_bake(scene), temp_output(mat, socket_fn, "EMIT" if bake_type == "EMIT" else "NORMAL"):
            if bake_type == "EMIT":
                bpy.ops.object.bake(type="EMIT", use_clear=clear, margin=margin)
            else:
                bpy.ops.object.bake(type="NORMAL", normal_space=normal_space, use_clear=clear, margin=margin)
    finally:
        tree.nodes.remove(target)
        for m, d in dummies:
            m.node_tree.nodes.remove(d)
        for o in hidden:
            o.hide_set(True)
    return img


def new_image(name, size, colour=False, float_buffer=False):
    img = bpy.data.images.get(name)
    if img and tuple(img.size) != (size, size):
        bpy.data.images.remove(img)
        img = None
    if img is None:
        img = bpy.data.images.new(name, size, size, alpha=True, float_buffer=float_buffer, is_data=not colour)
    img.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    img.generated_color = (0, 0, 0, 0)
    return img


def resize(arr, size):
    """Nearest/box resize of (h, w, c) to (size, size, c)."""
    h = arr.shape[0]
    if h == size:
        return arr
    if h > size:
        f = h // size
        return arr[:size * f, :size * f].reshape(size, f, size, f, -1).mean(axis=(1, 3))
    f = size // h
    return arr.repeat(f, 0).repeat(f, 1)


def coverage(mat, size):
    """Texels covered by this material's UV islands (plus bake margin)."""
    img = new_image("__me_tk_cover", size)
    px = np.zeros(size * size * 4, np.float32)
    img.pixels.foreach_set(px)
    def white(tree):
        rgb = tree.nodes.new("ShaderNodeRGB")
        rgb.name = "__me_tk_white"
        rgb.outputs[0].default_value = (1, 1, 1, 1)
        return rgb.outputs[0]
    bake_image(mat, img, "EMIT", white, clear=False, margin=0)
    n = mat.node_tree.nodes.get("__me_tk_white")
    if n:
        mat.node_tree.nodes.remove(n)
    m = imaging.pixels(img)[..., 0] > 0.5
    bpy.data.images.remove(img)
    return m


def paint_node(mat):
    return mat.node_tree.nodes.get(mat.get("me_tk_paint_node", "ME Paint"))


def preview_node(mat):
    return mat.node_tree.nodes.get("ME Game Preview")


# ------------------------------------------------------------------ fit lighting to the original
def fit_lighting(mat, size=1024):
    """Estimate key direction + sky/ambient balance from BioWare's original diffuse.

    Bakes object-space normals that include the original normal map, then fits, over normal-direction
    bins (albedo averages out within a bin), lum ≈ k*max(n·L,0) + u*t² + l*(1-t)² + a, t = n·up*0.5+0.5."""
    plan = json.loads(mat["me_tk_plan"])
    work = Path(bpy.context.scene["me_tk_work_dir"])
    export = Path(bpy.context.scene["me_tk_export_dir"])
    diff = next((t for t in plan["textures"] if any(g["role"] == "diffuse" for g in t["groups"])), None)
    norm = next((t for t in plan["textures"] if any(g["kind"] == "NORMAL" for g in t["groups"])), None)
    if not diff:
        raise RuntimeError("this material has no colour texture to fit against")
    nimg = new_image("__me_tk_fit_normals", size, float_buffer=True)
    full = None
    if norm:
        full = bpy.data.images.get(f"{imaging.safe_stem(layouts.short(norm['ifp']))}_full") if hasattr(imaging, "safe_stem") else None
        if full is None:
            p = work / "originals" / f"{_safe(layouts.short(norm['ifp']))}_full.png"
            full = imaging.load(p, "Non-Color") if p.exists() else None

    def normal_socket(tree):
        if full is None:
            return None
        tx = tree.nodes.new("ShaderNodeTexImage")
        tx.image = full
        nm = tree.nodes.new("ShaderNodeNormalMap")
        tree.links.new(tx.outputs["Color"], nm.inputs["Color"])
        return nm.outputs["Normal"]

    bake_image(mat, nimg, "NORMAL", normal_socket, normal_space="OBJECT")
    _cleanup_nodes(mat, ("ShaderNodeNormalMap",), keep_images=("__me_tk_fit_normals",))
    n = imaging.pixels(nimg)[..., :3] * 2 - 1
    covered = coverage(mat, size) & (np.linalg.norm(n, axis=-1) > 0.5)
    obj = objects_using(mat)[0]
    rot = np.array(obj.matrix_world.to_3x3().normalized())
    n = n @ rot.T                                          # object → world
    raw = resize(imaging.read_raw(export / diff["file"])[..., :3], size)
    col = np.where(raw <= 0.04045, raw / 12.92, ((raw + 0.055) / 1.055) ** 2.4)    # sRGB → linear
    lum = col @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    return _fit_local(n, lum, covered, size)


def _box(a, r):
    """Box blur (radius r) via cumulative sums, edge-clamped."""
    out = a.astype(np.float64)
    for axis in (0, 1):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (r + 1, r)
        c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis)
        hi = np.take(c, np.arange(2 * r + 1, c.shape[axis]), axis=axis)
        lo = np.take(c, np.arange(0, c.shape[axis] - 2 * r - 1), axis=axis)
        out = (hi - lo) / (2 * r + 1)
    return out.astype(np.float32)


def _fit_local(n, lum, covered, size):
    """Baked light from local co-variation: within a neighbourhood the material is ~constant while folds
    tilt the normal, so  lum/lum_local - 1 ≈ g · (n - n_local),  g = k·L / S_local."""
    r = max(2, size // 128)
    m = covered.astype(np.float32)
    w = _box(m, r) + 1e-6
    lum_l = _box(lum * m, r) / w
    n_l = np.stack([_box(n[..., i] * m, r) / w for i in range(3)], -1)
    inner = covered & (w > 0.95) & (lum_l > 0.02)
    rel = (lum / np.maximum(lum_l, 1e-3) - 1)[inner]
    dn = (n - n_l)[inner]
    keep = np.linalg.norm(dn, axis=-1) > 0.02              # only where the surface actually bends
    rel, dn = rel[keep], dn[keep]
    if len(rel) < 200:
        raise RuntimeError("not enough normal detail to read the baked lighting from")
    wts = np.ones(len(rel), np.float32)
    for _ in range(6):                                     # robust (Huber-style) reweighting
        g, *_ = np.linalg.lstsq(dn * wts[:, None], rel * wts, rcond=None)
        res = rel - dn @ g
        s = np.median(np.abs(res)) * 1.4826 + 1e-6
        wts = np.where(np.abs(res) < 1.5 * s, 1.0, 1.5 * s / np.abs(res)).astype(np.float32)
    pred = dn @ g
    r2 = 1 - np.sum(wts * (rel - pred) ** 2) / np.sum(wts * (rel - np.average(rel, weights=wts)) ** 2)
    contrast = float(np.linalg.norm(g))
    L = g / (contrast + 1e-8)
    # key share: S = a + k·max(n·L,0); relative slope k/S ≈ contrast at the average lit surface
    nl = float(np.clip((n[covered] @ L), 0, None).mean())
    k = 1.0
    a = max(k / max(contrast, 1e-3) - k * nl, 0.0)
    return {"direction": L.tolist(), "contrast": contrast, "key": k, "fill": a, "r2": float(r2),
            "samples": int(len(rel))}


def apply_fit(scene, fit):
    """Point the key arrow along the fitted direction and set fill (sky + ambient) for the fitted contrast."""
    key = lighting.ensure_key_object(scene)
    d = Vector(fit["direction"]).normalized()
    key.rotation_mode = "QUATERNION"
    key.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d)
    s = scene.me_tk
    fill = min(fit["fill"], 4.0)
    s.key_strength = 1.0
    # split the fill like the game's sky: mostly from above, some from below, a little flat ambient
    s.upper_sky = [fill * 0.6] * 3
    s.lower_sky = [fill * 0.25] * 3
    s.ambient = [fill * 0.15] * 3
    lighting.apply_rig_settings(scene)
    bpy.context.view_layer.update()


# ------------------------------------------------------------------ baked lighting layer
def bake_lighting_layer(mat, size=2048, layer_name="Baked Lighting"):
    """Bake the rig's lighting (through the painted normals) into an Overlay layer on the colour channel."""
    from bl_ext.user_default.ucupaint import layer_common, input_outputs
    from bl_ext.user_default.ucupaint.node_connections import reconnect_yp_nodes
    from bl_ext.user_default.ucupaint.node_arrangements import rearrange_yp_nodes
    prev = preview_node(mat)
    pn = paint_node(mat)
    if not prev or not pn:
        raise RuntimeError("not an ME Texture Kit paint material")
    work = Path(bpy.context.scene["me_tk_work_dir"])
    img = new_image(f"lighting_{_safe(mat.name)[-40:]}", size, float_buffer=True)
    bake_image(mat, img, "EMIT", lambda tree: prev.outputs["Lighting"])
    px = imaging.pixels(img)
    lum = px[..., :3].mean(-1)
    covered = lum > 1e-4
    mean = float(lum[covered].mean()) if covered.any() else 1.0
    # overlay map: 0.5 = neutral, brighter/darker around the mean lighting
    val = np.clip(0.5 * lum / mean, 0, 1)
    val[~covered] = 0.5
    out_path = work / "paint" / f"{img.name}.png"
    baked = imaging.save_array(imaging.gray(val), out_path, img.name + "_overlay")
    bpy.data.images.remove(img)
    gt = pn.node_tree
    yp = gt.yp
    colour_idx = next((i for i, c in enumerate(yp.channels) if c.name.startswith("Colour")), 0)
    existing = next((i for i, l in enumerate(yp.layers) if l.name == layer_name), None)
    if existing is not None:
        # refresh the image in place
        lay = yp.layers[existing]
        src = gt.nodes.get(lay.group_node).node_tree.nodes.get(lay.source)
        if src is not None:
            src.image = baked
        return baked
    yp.halt_update = True
    layer_common.add_new_layer(gt, layer_name, "IMAGE", colour_idx, "OVERLAY", "MIX", "BUMP_MAP", "UV",
                               image=baked, use_designated_idx=True, designated_parent_idx=-1, designated_index=0)
    yp.halt_update = False
    input_outputs.check_all_channel_ios(yp, yp_node=pn)
    reconnect_yp_nodes(gt)
    rearrange_yp_nodes(gt)
    return baked


# ------------------------------------------------------------------ export
def touched_channels(yp):
    """Names of channels that some enabled layer outside the Originals folder writes to."""
    out = set()
    names = [c.name for c in yp.channels]
    for lay in yp.layers:
        if lay.name == "Originals" or (lay.parent_idx >= 0 and yp.layers[lay.parent_idx].name == "Originals"):
            continue
        if not lay.enable or lay.type == "GROUP":
            continue
        for i, lc in enumerate(lay.channels):
            if lc.enable and i < len(names):
                out.add(names[i])
    if "Height" in out:                       # painted height becomes normal detail
        out |= {n for n, c in zip(names, yp.channels) if c.special_type == "NORMAL"}
    return out


def export_material(mat, out_dir, only_changed=True):
    """Bake each paint channel at the game texture's size, pack into the game layout, write TGAs.
    Returns [(ifp, tga path, changed)]."""
    plan = json.loads(mat["me_tk_plan"])
    export = Path(bpy.context.scene["me_tk_export_dir"])
    pn = paint_node(mat)
    if not pn:
        return []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    covers = {}
    touched = touched_channels(pn.node_tree.yp)
    for tex in plan["textures"]:
        if tex["shared"] or not tex["groups"]:
            continue
        size = int(tex.get("width") or 2048)
        todo = [g for g in tex["groups"] if pn.outputs.get(g["channel"]) is not None
                and (not only_changed or g["channel"] in touched)]
        name = layouts.short(tex["ifp"])
        path = out_dir / f"{name}.tga"
        if not todo:
            results.append({"ifp": tex["ifp"], "path": str(path), "changed": False,
                            "export": tex.get("export", True), "diff": 0.0})
            continue
        orig = resize(imaging.read_raw(export / tex["file"]), size)       # stored values 0..1
        if size not in covers:
            covers[size] = coverage(mat, size)
        cover = covers[size]
        packed = orig.copy()
        for g in tex["groups"]:
            sock = pn.outputs.get(g["channel"])
            if sock is None or (only_changed and g["channel"] not in touched):
                continue                      # untouched channels stay bit-exact from the original
            if g["kind"] == "NORMAL":
                img = new_image("__me_tk_bake", size, float_buffer=True)
                bake_image(mat, img, "NORMAL", lambda tree, s=sock: s, normal_space="TANGENT")
                n = imaging.pixels(img)[..., :3] * 2 - 1
                game = imaging.tangent_to_game(n)
                for i, c in enumerate("rgb"):
                    if c in g["src"]:
                        packed[..., i] = np.where(cover, game[..., i], packed[..., i])
            else:
                colour = g["kind"] == "RGB" and g["role"] in ("diffuse", "diffuse(ambient)", "diffuse-gray(tinted)")
                img = new_image("__me_tk_bake", size, colour=False, float_buffer=True)
                bake_image(mat, img, "EMIT", lambda tree, s=sock: s)
                px = imaging.pixels(img)
                if colour:
                    # emission bakes linear light; game colour textures store sRGB values
                    px = np.where(px <= 0.0031308, px * 12.92, 1.055 * np.power(np.clip(px, 0, None), 1 / 2.4) - 0.055)
                for c in g["src"]:
                    i = "rgba".index(c)
                    packed[..., i] = np.where(cover, px[..., i if g["kind"] == "RGB" else 0], packed[..., i])
        diff = np.abs(packed - orig)[cover]
        changed = bool(diff.size) and float(diff.mean()) > 1.0 / 255
        if changed or not only_changed:
            imaging.save_array(np.clip(packed, 0, 1), path, f"__export_{name}", fmt="TARGA_RAW")
        results.append({"ifp": tex["ifp"], "path": str(path), "changed": changed, "export": tex.get("export", True),
                        "diff": float(diff.mean() * 255) if diff.size else 0.0})
    img = bpy.data.images.get("__me_tk_bake")
    if img:
        bpy.data.images.remove(img)
    return results


def write_project(scene, results, out_path, mod_name, author=""):
    """Texture-creator project (open it in the mod manager → COMPILE MOD)."""
    package = scene.get("me_tk_package", "")
    game = scene.get("me_tk_game", "LE2")
    reps = []
    for r in results:
        if not r["changed"]:
            continue
        reps.append({"ifp": r["ifp"], "package": package, "image": r["path"]})
    suffix = "".join(ch for ch in mod_name if ch.isalnum() or ch == "_")[:40] or "TextureKit"
    proj = {"game": game, "modName": mod_name or "ME Texture Kit mod", "dlcSuffix": suffix, "author": author,
            "version": "1.0", "description": "Made with ME Texture Kit (Blender)", "mountPriority": 24000,
            "replacements": reps}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(proj, indent=2))
    return proj


# ------------------------------------------------------------------ utils
def _safe(s):
    import re
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def _cleanup_nodes(mat, kinds, keep_images=()):
    tree = mat.node_tree
    for n in list(tree.nodes):
        if n.bl_idname in kinds:
            tree.nodes.remove(n)
        elif n.bl_idname == "ShaderNodeTexImage" and not n.outputs[0].links and n.image and \
                n.image.name.endswith("_full"):
            tree.nodes.remove(n)
