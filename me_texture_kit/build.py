"""Import a character from the game and build Ucupaint paint stacks + Game Preview materials."""
import json
import re
from pathlib import Path

import bpy
import numpy as np

from . import imaging, layouts, lighting, shadergen


def _ucu():
    try:
        from bl_ext.user_default.ucupaint import Root, channel_common, layer_common, input_outputs
        from bl_ext.user_default.ucupaint.node_connections import reconnect_yp_nodes
        from bl_ext.user_default.ucupaint.node_arrangements import rearrange_yp_nodes
    except ImportError as e:
        raise RuntimeError("Ucupaint is not installed/enabled (Edit > Preferences > Get Extensions)") from e
    return Root, channel_common, layer_common, input_outputs, reconnect_yp_nodes, rearrange_yp_nodes


def safe(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


# ------------------------------------------------------------------ import
def import_glb(export_dir, collection_name):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(Path(export_dir) / "character.glb"))
    new = [o for o in bpy.data.objects if o not in before]
    coll = bpy.data.collections.get(collection_name) or bpy.data.collections.new(collection_name)
    if coll.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(coll)
    # LE characters face +X; turn them to face the front view (-Y) under one root empty.
    others = [o for o in bpy.data.objects if o.name.endswith(" (root)") and o.type == "EMPTY"]
    root = bpy.data.objects.new(f"{collection_name} (root)", None)
    root.location.x = 1.0 * len(others)        # side by side instead of stacked
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.2
    coll.objects.link(root)
    keep = [root]
    for ob in new:
        drop = (ob.type == "MESH" and (re.search(r"_LOD\d+$", ob.name) or not ob.data.materials
                                      or ob.name.lower().startswith("icosphere"))) or \
               (ob.type == "EMPTY" and ob.name.startswith("Socket"))
        if drop:
            bpy.data.objects.remove(ob, do_unlink=True)
            continue
        for c in list(ob.users_collection):
            c.objects.unlink(ob)
        coll.objects.link(ob)
        keep.append(ob)
    for ob in keep[1:]:
        if ob.parent is None:
            ob.parent = root
    root.rotation_euler = (0.0, 0.0, -1.5707963)
    return keep


# ------------------------------------------------------------------ organisation
PARTS = (("Outfit", None), ("Weapon", r"(^|\.)BIOG_WPN_|(^|\.)WPN_"), ("Head", r"_HED_"), ("Hair", r"_HIR_"),
         ("Headgear", r"_HGR_"))
HIDDEN_PARTS = ("Weapon",)     # props some packages carry (Liara's heavy weapons); parked hidden


def part_of(mesh_ifp):
    for part, pat in PARTS[1:]:
        if re.search(pat, mesh_ifp, re.I):
            return part
    return "Outfit"


def _variant_rank(mesh_ifp):
    """DLC packages also carry the base outfit's meshes; the outfit's own mesh is the ALT / later-letter one
    (Miranda LGTa->LGTc, Garrus HVYb->HVYc, Tali LGTa->LGT_ALT, Grunt HED->HED_ALT)."""
    name = mesh_ifp.split(".")[-1]
    m = re.search(r"(?:LGT|MED|HVY)([a-z])_", name)
    return (1 if re.search(r"ALT|TEMP", mesh_ifp, re.I) else 0, m.group(1) if m else "")


def _child_collection(parent, name):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
    if c.name not in parent.children:
        parent.children.link(c)
    return c


def _layer_collection(coll, view_layer=None):
    def walk(lc):
        if lc.collection == coll:
            return lc
        for ch in lc.children:
            r = walk(ch)
            if r:
                return r
    return walk((view_layer or bpy.context.view_layer).layer_collection)


def organise(objs, data, coll):
    """Sort an import into '<pkg> · Outfit/Head/Hair/Headgear', park replaced base-outfit meshes in a hidden
    '<pkg> · Base outfit (unused)' and the armatures in a hidden '<pkg> · Rigs' collection."""
    pkg = coll.name
    gltf_to_mesh = {s["gltfName"]: m for m in data["meshes"] for s in m["slots"] if s.get("gltfName")}
    mesh_obs = {}
    for ob in objs:
        if ob.type != "MESH":
            continue
        for mat in ob.data.materials:
            m = gltf_to_mesh.get(re.sub(r"\.\d{3}$", "", mat.name)) if mat else None
            if m:
                mesh_obs[ob] = m
                break
    by_part = {}
    for ob, m in mesh_obs.items():
        by_part.setdefault(part_of(m["mesh"]), []).append((ob, m))
    unused = set()
    for part, items in by_part.items():
        if part in HIDDEN_PARTS:
            continue
        ranks = {ob: _variant_rank(m["mesh"]) for ob, m in items}
        if len(set(ranks.values())) > 1:
            best = max(ranks.values())
            unused |= {ob for ob, r in ranks.items() if r != best}
    # an outfit mesh with its own headgear material (Miranda LGTc) replaces the separate headgear mesh
    if any(re.search(r"_HGR_", s.get("gltfName", ""), re.I) for ob, m in by_part.get("Outfit", ())
           if ob not in unused for s in m["slots"]):
        unused |= {ob for ob, _ in by_part.get("Headgear", ())}

    def move(ob, target):
        for c in list(ob.users_collection):
            c.objects.unlink(ob)
        target.objects.link(ob)

    hidden = []
    for part, _ in PARTS:
        obs = [ob for ob, m in mesh_obs.items() if part_of(m["mesh"]) == part and ob not in unused]
        if obs:
            c = _child_collection(coll, f"{pkg} · {part}")
            for ob in obs:
                move(ob, c)
            if part in HIDDEN_PARTS:
                hidden.append(c)
    if unused:
        c = _child_collection(coll, f"{pkg} · Base outfit (unused)")
        for ob in unused:
            move(ob, c)
        hidden.append(c)
    rigs = [ob for ob in objs if ob.type == "ARMATURE"]
    if rigs:
        c = _child_collection(coll, f"{pkg} · Rigs")
        for ob in rigs:
            move(ob, c)
        hidden.append(c)
    for c in hidden:
        lc = _layer_collection(c)
        if lc:
            lc.hide_viewport = True     # eye icon: hidden but still evaluated, so meshes keep their pose
        c.hide_render = True
    junk = bpy.data.collections.get("glTF_not_exported")
    if junk and not junk.all_objects:
        bpy.data.collections.remove(junk)
    return sorted(ob.name for ob in unused)


def set_rigs_visible(visible):
    for c in bpy.data.collections:
        if c.name.endswith(" · Rigs"):
            lc = _layer_collection(c)
            if lc:
                lc.hide_viewport = not visible


def use_game_colour_management(scene):
    """The game writes plain sRGB; Blender's default AgX tone mapping washes the preview out."""
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0


# ------------------------------------------------------------------ originals
def prepare_originals(export_dir, work_dir, tex, game):
    """Per paint group → original image (colour as-is; single channels as grey; normals as forms/detail)."""
    src = imaging.load(Path(export_dir) / tex["file"], "sRGB" if tex.get("srgb", True) else "Non-Color")
    out = {}
    px = None
    for g in tex["groups"]:
        if g["kind"] == "RGB":
            src.colorspace_settings.name = "sRGB" if g["role"] in ("diffuse", "diffuse(ambient)", "diffuse-gray(tinted)") else "Non-Color"
            out[g["channel"]] = {"image": src}
            continue
        if px is None:
            px = imaging.read_raw(Path(export_dir) / tex["file"])   # real alpha (load() hides it)
        stem = safe(layouts.short(tex["ifp"]))
        if g["kind"] == "VALUE":
            ci = "rgba".index(g["src"])
            p = Path(work_dir) / "originals" / f"{stem}_{g['src'].upper()}.png"
            out[g["channel"]] = {"image": imaging.save_array(imaging.gray(px[..., ci]), p, p.stem)}
        elif g["kind"] == "NORMAL":
            n = imaging.game_to_tangent(px, g["src"])
            forms, detail = imaging.split_forms_detail(n)
            pf = Path(work_dir) / "originals" / f"{stem}_forms.png"
            pd = Path(work_dir) / "originals" / f"{stem}_detail.png"
            pn = Path(work_dir) / "originals" / f"{stem}_full.png"
            out[g["channel"]] = {
                "forms": imaging.save_array(imaging.tangent_to_image(forms), pf, pf.stem),
                "detail": imaging.save_array(imaging.tangent_to_image(detail), pd, pd.stem),
                "full": imaging.save_array(imaging.tangent_to_image(n), pn, pn.stem),
            }
    return out


# ------------------------------------------------------------------ material
PREVIEW_INPUT = {"diffuse": "Colour", "diffuse(ambient)": "Colour", "diffuse-gray(tinted)": "Colour",
                 "wrap/scatter": "Wrap", "spec": "Highlight", "gloss": "Gloss", "reflection": "Reflection",
                 "emissive": "Glow", "opacity": "Opacity"}


def build_material(obj, mat, slot, game, export_dir, work_dir, scene):
    Root, channel_common, layer_common, input_outputs, reconnect_yp_nodes, rearrange_yp_nodes = _ucu()
    plan = layouts.plan_slot(game, slot)
    consts = layouts.preview_constants(plan)
    tree = mat.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)
    prev = tree.nodes.new("ShaderNodeGroup")
    prev.node_tree = lighting.ensure_preview_group()
    prev.location = (500, 0)
    prev.name = "ME Game Preview"
    tree.links.new(prev.outputs["Shader"], out.inputs["Surface"])
    prev.inputs["Gloss Scale"].default_value = consts["gloss_scale"]
    prev.inputs["Highlight Scale"].default_value = consts["spec_scale"]
    prev.inputs["Glow Scale"].default_value = consts["emissive_scale"]
    prev.inputs["Reflection Strength"].default_value = consts["cube_intensity"]
    prev.inputs["Scatter"].default_value = tuple(consts["scatter"]) + (1.0,)
    mat["me_tk_plan"] = json.dumps(plan)
    mat["me_tk_game"] = game
    mat["me_tk_export_dir"] = str(export_dir)
    mat["me_tk_work_dir"] = str(work_dir)

    paint = [t for t in plan["textures"] if t["groups"] and not t["shared"]] if plan.get("paintable") else []
    if not paint:
        # Not paintable (eyes, lashes, visors) or nothing editable: show the game's colour texture.
        for t in plan["textures"]:
            if any(g["role"] in ("diffuse", "diffuse(ambient)") for g in t["groups"]):
                img = imaging.load(Path(export_dir) / t["file"])
                n = tree.nodes.new("ShaderNodeTexImage")
                n.image = img
                n.location = (100, 0)
                tree.links.new(n.outputs["Color"], prev.inputs["Colour"])
                break
        _game_shader(mat, plan, slot, game, export_dir, None)
        return plan

    # Ucupaint stack
    bpy.context.view_layer.objects.active = obj
    obj.active_material_index = list(obj.data.materials).index(mat)
    gt = Root.create_new_group_tree(mat, f"ME {safe(mat.name)[-40:]}")
    yp = gt.yp
    groups = [g for t in paint for g in t["groups"]]
    if any(g["kind"] == "NORMAL" for g in groups):
        # Ucupaint pairs a normal channel with a height channel; painted height folds into the normal output
        h = channel_common.create_new_yp_channel(gt, "Height", "VALUE", non_color=True, special_type="HEIGHT")
        channel_common.set_default_height_channel_prop(h)
    for g in groups:
        kind = {"RGB": "RGB", "VALUE": "VALUE", "NORMAL": "VECTOR"}[g["kind"]]
        colour = g["kind"] == "RGB" and g["role"] in ("diffuse", "diffuse(ambient)", "diffuse-gray(tinted)")
        channel_common.create_new_yp_channel(gt, g["channel"], kind, non_color=not colour,
                                             special_type="NORMAL" if g["kind"] == "NORMAL" else "NONE")
    node = tree.nodes.new("ShaderNodeGroup")
    node.node_tree = gt
    node.location = (100, 0)
    node.name = "ME Paint"
    tree.nodes.active = node
    input_outputs.check_all_channel_ios(yp, yp_node=node)
    yp.use_linear_blending = True

    originals = {}
    for t in paint:
        originals.update(prepare_originals(export_dir, work_dir, t, game))

    # Layers: folder "Originals" with one layer per channel (normal: forms + detail)
    normal_layers = []
    yp.halt_update = True
    folder = layer_common.add_new_layer(gt, "Originals", "GROUP", -1, "MIX", "MIX", "BUMP_MAP", "UV")
    for ci, ch in enumerate(yp.channels):
        o = originals.get(ch.name)
        if not o:
            continue
        if "forms" in o:
            for label, img, nblend in (("Original Normal · Forms", o["forms"], "MIX"),
                                        ("Original Normal · Detail", o["detail"], "OVERLAY")):
                layer_common.add_new_layer(gt, label, "IMAGE", ci, "MIX", nblend, "NORMAL_MAP", "UV",
                                           image=img, use_designated_idx=True, designated_parent_idx=0,
                                           designated_index=len(yp.layers))
                normal_layers.append((label, ci, nblend))
        else:
            layer_common.add_new_layer(gt, f"Original · {ch.name}", "IMAGE", ci, "MIX", "MIX", "BUMP_MAP", "UV",
                                       image=o["image"], use_designated_idx=True, designated_parent_idx=0,
                                       designated_index=len(yp.layers))

    # Starter paint layer above the originals (colour channel), like a fresh layer in Substance
    yp.halt_update = False
    # add_new_layer does not apply the normal settings to layers created inside a group; set them now
    for label, ci, nblend in normal_layers:
        lc = yp.layers[label].channels[ci]   # look up by name: layer handles go stale as the list grows
        lc.normal_map_type = "NORMAL_MAP"
        lc.normal_blend_type = nblend
    input_outputs.check_all_channel_ios(yp, yp_node=node)
    reconnect_yp_nodes(gt)
    rearrange_yp_nodes(gt)

    # Wire paint channels into the preview
    linked = set()
    for g in groups:
        sock = node.outputs.get(g["channel"])
        if sock is None:
            continue
        if g["kind"] == "NORMAL":
            if "Normal" not in linked:
                tree.links.new(sock, prev.inputs["Normal"])
                prev.inputs["Use Normal"].default_value = 1.0
                linked.add("Normal")
            continue
        target = PREVIEW_INPUT.get(g["role"])
        if target and target not in linked:
            tree.links.new(sock, prev.inputs[target])
            linked.add(target)
    if "Highlight" not in linked:
        prev.inputs["Highlight"].default_value = (0.15, 0.15, 0.15, 1)
    mat["me_tk_paint_node"] = node.name
    _game_shader(mat, plan, slot, game, export_dir, node)
    return plan


def _game_shader(mat, plan, slot, game, export_dir, paint_node):
    """Swap the generic preview for the material's own game shader; keep the generic one if that fails."""
    try:
        shadergen.attach(mat, plan, slot, game, export_dir, paint_node)
        mat["me_tk_shader_error"] = ""
    except Exception as e:  # noqa: BLE001
        print(f"ME Texture Kit: game shader for {mat.name} unavailable ({e}); using the generic preview")
        mat["me_tk_shader_error"] = str(e)


# ------------------------------------------------------------------ whole character
def build_character(context, game, package, export_dir, work_dir):
    scene = context.scene
    lighting.ensure_rig(scene)
    lighting.ensure_preview_group()
    data = json.loads((Path(export_dir) / "materials.json").read_text())
    slots_by_name = {}
    for m in data["meshes"]:
        for s in m["slots"]:
            if s.get("gltfName"):
                slots_by_name[s["gltfName"]] = s
    objs = import_glb(export_dir, Path(package).stem)
    unused = organise(objs, data, bpy.data.collections[Path(package).stem])
    use_game_colour_management(scene)
    done = set()
    report = []
    for ob in objs:
        if ob.type != "MESH":
            continue
        for mat in ob.data.materials:
            if not mat or mat.name in done:
                continue
            base = re.sub(r"\.\d{3}$", "", mat.name)
            slot = slots_by_name.get(base)
            if not slot:
                continue
            plan = build_material(ob, mat, slot, game, export_dir, work_dir, scene)
            done.add(mat.name)
            report.append((mat.name, plan))
    scene["me_tk_game"] = game
    scene["me_tk_package"] = data.get("package") or package   # package the textures are exported from
    scene["me_tk_export_dir"] = str(export_dir)
    scene["me_tk_work_dir"] = str(work_dir)
    return report


# ------------------------------------------------------------------ upgrade files made by older versions
def export_is_stale(export_dir, game):
    """Exports made before 2026-11-07 lack the textures a master samples without a parameter
    ("Texture(TextureIndex=N)"); the game shader then falls back to constants for them."""
    data = json.loads((Path(export_dir) / "materials.json").read_text())
    for m in data["meshes"]:
        for s in m["slots"]:
            pack = shadergen.find_pack(game, s.get("master"))
            if not pack:
                continue
            want = {t for t in pack["uniforms"]["tex"].values() if t.startswith("Texture(")}
            if want - set(s.get("textures", {})):
                return True
    return False


def update_material(mat, scene):
    """Regenerate the kit's single-channel Originals (older versions extracted alpha as solid white) and
    (re)build the material's game shader. The user's own layers are not touched."""
    plan = json.loads(mat["me_tk_plan"])
    game = mat.get("me_tk_game") or scene.get("me_tk_game")
    export_dir = Path(mat.get("me_tk_export_dir") or scene.get("me_tk_export_dir"))
    work_dir = Path(mat.get("me_tk_work_dir") or scene.get("me_tk_work_dir"))
    data = json.loads((export_dir / "materials.json").read_text())
    slot = next((s for m in data["meshes"] for s in m["slots"]
                 if s.get("gltfName") == re.sub(r"\.\d{3}$", "", mat.name)), None)
    if slot is None:
        raise KeyError(f"{mat.name} not in {export_dir / 'materials.json'}")
    for t in plan["textures"]:
        values = [g for g in t["groups"] if g["kind"] == "VALUE"]
        if not values or t["shared"]:
            continue
        px = imaging.read_raw(export_dir / t["file"])
        stem = safe(layouts.short(t["ifp"]))
        for g in values:
            p = work_dir / "originals" / f"{stem}_{g['src'].upper()}.png"
            imaging.save_array(imaging.gray(px[..., "rgba".index(g["src"])]), p, p.stem)
    node = mat.node_tree.nodes.get(mat.get("me_tk_paint_node", "ME Paint"))
    _game_shader(mat, plan, slot, game, export_dir, node)
    return mat.get("me_tk_shader_error", "")
