"""ME Texture Kit — paint Mass Effect LE character textures in Blender with Ucupaint.

Sidebar (N) → "ME Kit" tab:
  1. Import: game → character → outfit; pulls mesh + textures + material layout from your LE install
  2. Lighting: game lighting rig (key arrow + sky/ambient), Game Preview, fit to BioWare's original
  3. Bake lighting into a Colour layer
  4. Export: game-layout TGAs + a texture-creator project for the mod manager
"""
import json
import traceback
from pathlib import Path

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    PointerProperty,
    StringProperty
)

from . import bake, build, helper, lighting


def _prefs(context=None):
    ctx = context or bpy.context
    addon = ctx.preferences.addons.get(__package__)
    return addon.preferences if addon else None


class METK_Preferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    workspace: StringProperty(
        name="Workspace",
        subtype="DIR_PATH",
        default=str(helper.DEFAULT_WORKSPACE),
        description="Where exports, original splits, paint images and .blend files go"
    )
    game_path: StringProperty(
        name="Game install (optional)",
        subtype="DIR_PATH",
        default="",
        description="Leave empty to use the mod manager's setting"
    )
    helper_path: StringProperty(
        name="m3m-apply.exe (optional)",
        subtype="FILE_PATH",
        default=""
    )

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "workspace")
        col.prop(self, "game_path")
        col.prop(self, "helper_path")


def _upd_rig(self, context):
    lighting.apply_rig_settings(context.scene)


def _character_items(self, context):
    try:
        items = [(name, name, "") for name, _ in helper.characters(self.game, _prefs(context))]
    except Exception as e:  # noqa: BLE001
        items = [("", f"(catalog unavailable: {e})", "")]
    _character_items.cache = items
    return items or [("", "(none)", "")]


def _outfit_items(self, context):
    try:
        for name, pkgs in helper.characters(self.game, _prefs(context)):
            if name == self.character:
                items = [(p["file"], helper.outfit_label(p), p["file"]) for p in pkgs]
                _outfit_items.cache = items
                return items
    except Exception:  # noqa: BLE001
        pass
    _outfit_items.cache = [("", "(none)", "")]
    return _outfit_items.cache


class METK_Settings(bpy.types.PropertyGroup):
    game: EnumProperty(name="Game", items=[("LE2", "Mass Effect 2 LE", ""), ("LE3", "Mass Effect 3 LE", "")])
    character: EnumProperty(name="Character", items=_character_items)
    outfit: EnumProperty(name="Outfit", items=_outfit_items)

    key_colour: FloatVectorProperty(name="Key Light", subtype="COLOR", size=3, min=0, default=(1.0, 0.96, 0.9), update=_upd_rig)
    key_strength: FloatProperty(name="Key Strength", min=0, soft_max=4, default=1.0, update=_upd_rig)
    upper_sky: FloatVectorProperty(name="Upper Sky", subtype="COLOR", size=3, min=0, default=(0.32, 0.34, 0.38), update=_upd_rig)
    lower_sky: FloatVectorProperty(name="Lower Sky", subtype="COLOR", size=3, min=0, default=(0.10, 0.09, 0.08), update=_upd_rig)
    ambient: FloatVectorProperty(name="Ambient", subtype="COLOR", size=3, min=0, default=(0.04, 0.04, 0.045), update=_upd_rig)

    bake_size: EnumProperty(name="Bake Size", items=[("1024", "1024", ""), ("2048", "2048", ""), ("4096", "4096", "")],
                            default="2048")
    showing_original: BoolProperty(default=False)
    show_rigs: BoolProperty(name="Show Rigs", default=False,
                            description="Show the armatures (bones). Hidden by default: texturing doesn't need them",
                            update=lambda self, ctx: build.set_rigs_visible(self.show_rigs))
    mod_name: StringProperty(name="Mod Name", default="")
    author: StringProperty(name="Author", default="")


class METK_OT_import(bpy.types.Operator):
    """Export the chosen outfit from the game and build paint stacks"""
    bl_idname = "me_tk.import_outfit"
    bl_label = "Import Outfit"
    bl_options = {"REGISTER", "UNDO"}

    export_dir: StringProperty(default="", options={"HIDDEN"})   # testing: reuse an existing export

    def execute(self, context):
        s = context.scene.me_tk
        prefs = _prefs(context)
        package = s.outfit
        if not package and not self.export_dir:
            self.report({"ERROR"}, "Pick a character and outfit first")
            return {"CANCELLED"}
        ws = Path(prefs.workspace if prefs else helper.DEFAULT_WORKSPACE)
        name = Path(package).stem if package else Path(self.export_dir).name
        work = ws / s.game / name
        try:
            if self.export_dir:
                export = Path(self.export_dir)
            else:
                export = work / "export"
                if not (export / "materials.json").exists():
                    self.report({"INFO"}, "Exporting from the game (about 20 s)...")
                    helper.export_character(s.game, package, export, prefs)
            report = build.build_character(context, s.game, package or name, export, work)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        for space in (a.spaces.active for a in context.screen.areas if a.type == "VIEW_3D") if context.screen else ():
            space.shading.type = "MATERIAL"
        self.report({"INFO"}, f"Imported {name}: {len(report)} materials")
        return {"FINISHED"}


def _me_materials(context, only_active=False):
    mats = []
    obs = [context.active_object] if only_active and context.active_object else context.scene.objects
    for ob in obs:
        if ob and ob.type == "MESH":
            for m in ob.data.materials:
                if m and m.get("me_tk_plan") and bake.paint_node(m) and m not in mats:
                    mats.append(m)
    return mats


class METK_OT_update(bpy.types.Operator):
    """Upgrade materials imported by an older version: each material gets its own game shader and the
    Originals masks are re-extracted. Your own layers are not changed"""
    bl_idname = "me_tk.update_materials"
    bl_label = "Update Materials"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        mats = [m for m in bpy.data.materials if m.get("me_tk_plan")]
        if not mats:
            self.report({"ERROR"}, "No ME Texture Kit materials in this file")
            return {"CANCELLED"}
        lighting.ensure_rig(context.scene)
        build.use_game_colour_management(context.scene)
        # refresh exports that predate the master-texture fix (re-reads the game; the paint/ folder is untouched)
        prefs = _prefs(context)
        exports = {}
        for m in mats:
            d = m.get("me_tk_export_dir") or context.scene.get("me_tk_export_dir")
            g = m.get("me_tk_game") or context.scene.get("me_tk_game")
            if d and g:
                exports[d] = g
        for d, g in exports.items():
            try:
                if build.export_is_stale(d, g):
                    pkg = json.loads((Path(d) / "materials.json").read_text()).get("package")
                    if pkg:
                        self.report({"INFO"}, f"Re-exporting {Path(pkg).name} from the game...")
                        helper.export_character(g, pkg, Path(d), prefs)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self.report({"WARNING"}, f"Could not refresh {d}: {e}")
        failed = []
        for m in mats:
            try:
                err = build.update_material(m, context.scene)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                err = str(e)
            if err:
                failed.append(m.name)
        if failed:
            self.report({"WARNING"}, f"Updated {len(mats) - len(failed)}/{len(mats)}; generic preview kept for: "
                                     + ", ".join(failed)[:300])
        else:
            self.report({"INFO"}, f"Updated {len(mats)} materials")
        return {"FINISHED"}


class METK_OT_fit(bpy.types.Operator):
    """Experimental: estimate the key-light direction baked into BioWare's original colour texture"""
    bl_idname = "me_tk.fit_lighting"
    bl_label = "Fit to Original (experimental)"

    def execute(self, context):
        ob = context.active_object
        mat = ob.active_material if ob else None
        if not mat or not mat.get("me_tk_plan"):
            self.report({"ERROR"}, "Select a mesh and its ME material slot first")
            return {"CANCELLED"}
        try:
            fit = bake.fit_lighting(mat, 1024)
        except Exception as e:  # noqa: BLE001
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        if fit["r2"] < 0.15:
            self.report({"WARNING"}, f"No consistent light direction found (R²={fit['r2']:.2f}); "
                                     "set the key light by eye with the A/B toggle")
            return {"CANCELLED"}
        bake.apply_fit(context.scene, fit)
        self.report({"INFO"}, f"Key light fitted (R²={fit['r2']:.2f})")
        return {"FINISHED"}


class METK_OT_ab(bpy.types.Operator):
    """Hide/show every layer except Originals, to compare BioWare's texture with yours under the same light"""
    bl_idname = "me_tk.toggle_ab"
    bl_label = "A/B: Original vs Mine"

    def execute(self, context):
        s = context.scene.me_tk
        s.showing_original = not s.showing_original
        for m in _me_materials(context):
            yp = bake.paint_node(m).node_tree.yp
            for lay in yp.layers:
                in_originals = lay.name == "Originals" or (lay.parent_idx >= 0 and yp.layers[lay.parent_idx].name == "Originals")
                if not in_originals:
                    if s.showing_original:
                        lay["me_tk_was_enabled"] = lay.enable
                        lay.enable = False
                    else:
                        lay.enable = bool(lay.get("me_tk_was_enabled", True))
        return {"FINISHED"}


class METK_OT_bake_lighting(bpy.types.Operator):
    """Bake the game lighting rig (through your painted normals) into a 'Baked Lighting' overlay layer"""
    bl_idname = "me_tk.bake_lighting"
    bl_label = "Bake Lighting Layer"

    all_materials: BoolProperty(name="All ME materials", default=False)

    def execute(self, context):
        size = int(context.scene.me_tk.bake_size)
        mats = _me_materials(context) if self.all_materials else \
            [m for m in [context.active_object.active_material] if m and m.get("me_tk_plan")] if context.active_object else []
        if not mats:
            self.report({"ERROR"}, "Select a mesh with an ME paint material")
            return {"CANCELLED"}
        for m in mats:
            try:
                bake.bake_lighting_layer(m, size)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self.report({"ERROR"}, f"{m.name}: {e}")
                return {"CANCELLED"}
        self.report({"INFO"}, f"Baked lighting into {len(mats)} material(s) — adjust the layer's opacity in Ucupaint")
        return {"FINISHED"}


class METK_OT_export(bpy.types.Operator):
    """Bake your paint stacks into game-layout TGAs and write a texture-creator project"""
    bl_idname = "me_tk.export"
    bl_label = "Export Textures + Project"

    def execute(self, context):
        sc = context.scene
        s = sc.me_tk
        if "me_tk_work_dir" not in sc:
            self.report({"ERROR"}, "Import an outfit first")
            return {"CANCELLED"}
        work = Path(sc["me_tk_work_dir"])
        out = work / "export_tga"
        results = []
        try:
            for m in _me_materials(context):
                results += bake.export_material(m, out)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        changed = [r for r in results if r["changed"]]
        if not changed:
            self.report({"WARNING"}, "Nothing differs from the originals yet — paint something first")
            return {"CANCELLED"}
        name = s.mod_name or f"{sc.get('me_tk_package', 'Texture')} Kit mod"
        proj = work / f"{bake._safe(name)}.json"
        bake.write_project(sc, changed, proj, name, s.author)
        projects_dir = Path.home() / ".local/share/linux_mele_mod_manager/texture_projects"
        try:
            projects_dir.mkdir(parents=True, exist_ok=True)
            (projects_dir / proj.name).write_text(proj.read_text())
        except OSError:
            pass
        self.report({"INFO"}, f"Exported {len(changed)} texture(s). Open '{proj.name}' in the mod manager's "
                              "Texture Creator and press COMPILE MOD")
        return {"FINISHED"}


class METK_PT_main(bpy.types.Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "ME Kit"
    bl_label = "ME Texture Kit"

    def draw(self, context):
        s = context.scene.me_tk
        col = self.layout.column()
        box = col.box()
        box.label(text="1. Import", icon="IMPORT")
        box.prop(s, "game")
        box.prop(s, "character")
        box.prop(s, "outfit")
        box.operator(METK_OT_import.bl_idname, icon="OUTLINER_OB_ARMATURE")
        box.operator(METK_OT_update.bl_idname, icon="FILE_REFRESH")
        box.prop(s, "show_rigs", icon="ARMATURE_DATA")

        box = col.box()
        box.label(text="2. Game lighting", icon="LIGHT_SUN")
        box.label(text=f"Rotate '{lighting.KEY_OBJECT}' to move the key light")
        for p in ("key_colour", "key_strength", "upper_sky", "lower_sky", "ambient"):
            box.prop(s, p)
        row = box.row()
        row.operator(METK_OT_ab.bl_idname, icon="HIDE_ON" if s.showing_original else "HIDE_OFF",
                     depress=s.showing_original)
        box.operator(METK_OT_fit.bl_idname, icon="EXPERIMENTAL")

        box = col.box()
        box.label(text="3. Baked lighting", icon="SHADING_RENDERED")
        box.prop(s, "bake_size")
        box.operator(METK_OT_bake_lighting.bl_idname, text="Bake for Selected").all_materials = False
        box.operator(METK_OT_bake_lighting.bl_idname, text="Bake for All").all_materials = True

        box = col.box()
        box.label(text="4. Export", icon="EXPORT")
        box.prop(s, "mod_name")
        box.prop(s, "author")
        box.operator(METK_OT_export.bl_idname, icon="FILE_IMAGE")


classes = (METK_Preferences, METK_Settings, METK_OT_import, METK_OT_update, METK_OT_fit, METK_OT_ab, METK_OT_bake_lighting,
           METK_OT_export, METK_PT_main)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.me_tk = PointerProperty(type=METK_Settings)
    if lighting._on_depsgraph not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(lighting._on_depsgraph)


def unregister():
    if lighting._on_depsgraph in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(lighting._on_depsgraph)
    del bpy.types.Scene.me_tk
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
