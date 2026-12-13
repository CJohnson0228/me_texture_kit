# Studying ME Texture Kit

A study copy of the Blender add-on built for Mass Effect LE texture modding.
The live original stays in `/mnt/projects/MELE_Linux/mod_manager/blender/`
(the mod manager calls into it), so edit freely here without breaking anything.

## Reading order (easy → advanced)

| # | File | Lines | What to learn from it |
|---|------|------:|-----------------------|
| 1 | `me_texture_kit/blender_manifest.toml` | 15 | How a Blender 4.2+ **extension** declares itself (id, version, permissions). |
| 2 | `me_texture_kit/__init__.py` | 354 | The add-on skeleton: `AddonPreferences`, a `PropertyGroup` stored on the scene, `Operator` classes (`bl_idname`, `execute`, `invoke`), a sidebar `Panel`, and `register()` / `unregister()`. **Start here.** |
| 3 | `helper.py` | 127 | Running an external program (`m3m-apply` via wine) from Python with `subprocess`. |
| 4 | `layouts.py` | 131 | Data-driven code: game texture channel layouts read from JSON. |
| 5 | `imaging.py` | 156 | Pixel work with `bpy.types.Image` + numpy (packing/unpacking channels). |
| 6 | `build.py` | 424 | Building materials and Ucupaint layer stacks from code: `bpy.data.materials`, node trees, links. |
| 7 | `lighting.py` | 233 | Driving a light rig and a **depsgraph handler** (code that runs when the scene changes). |
| 8 | `bake.py` | 423 | Scripted Cycles baking: bake settings, image targets, save to disk. Directly relevant to TA bake pipelines. |
| 9 | `dxir.py` | 643 | Advanced: parses DirectX shader bytecode disassembly into a small IR and constant-folds it. Compiler-style code. |
| 10 | `shadergen.py` | 520 | Advanced: turns that IR into Blender shader nodes, i.e. a game shader recreated as a node graph. Great shader-TA material. |

`tools/batch_outfits.py` shows headless batch processing (`blender -b --python ...`), a core pipeline-TA skill.
`related_tools/shader-survey/` holds the offline Python tools that produced `data/shaders_*.json` (not part of the add-on).

## Try it

To run your study copy instead of the original, disable "ME Texture Kit" in Blender, then symlink:

    ln -s /mnt/projects/Blender_Addons/me_texture_kit/me_texture_kit ~/.config/blender/5.3/extensions/user_default/me_texture_kit_study

Note: the `id` in `blender_manifest.toml` must match the folder name for Blender to load it, so change `id` to
`me_texture_kit_study` first. Use **F3 → Reload Scripts** after editing.
