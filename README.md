# ME Texture Kit (Blender add-on)

Substance-style texturing of Mass Effect LE (LE2/LE3) characters in Blender 4.2+/5.x on top of Ucupaint.

- **Import**: game → character → outfit (texture-creator catalog); `m3m-apply character-export` pulls the LE meshes
  (.glb), every texture at full size and each slot's master-material layout.
- **Stacks**: one Ucupaint channel per *game* channel, named by its measured role (`data/roles_LE*.json`, from
  `tools/shader-survey`), an `Originals` folder (one layer per channel; normal split into Forms + Detail so that
  RNM(forms, detail) == original), Height paired with Normal.
- **Game shaders**: each material's master light + base-pass pixel shaders (DXBC disassembly, packed into
  `data/shaders_LE*.json` by `tools/shader-survey/pack_shaders.py`) are translated by `dxir.py` into a constant-folded
  scalar graph with the instance's parameters, and emitted as nodes by `shadergen.py` (`ME Shader · <material>`).
  Inputs: tangent frame from Normal Map nodes (game Y = -bitangent), rig key light / sky / ambient, paint channels
  converted to what the GPU samples (sRGB decode for sRGB DXT textures). Cube maps → sky gradient.
  Checks: `tools/shader-survey/test_dxir.py` (IR vs dxsim, every master) and `blender/tools/batch_outfits.py`
  (imports + renders every companion outfit).
- **Generic preview** (`ME Game Preview`): approximate model kept as fallback and as the bake's lighting source.
  Rig = `ME Key Light` arrow + sky/ambient colours (depsgraph handler keeps the direction live).
- **Baked Lighting**: Cycles-bakes the rig through the painted normals into an Overlay layer (0.5 = neutral).
- **Export**: bakes only channels that non-Originals layers touch, packs into the game layout at the texture's
  size (untouched channels bit-exact), writes TGAs + a texture-creator project.

Dev install: symlink `blender/me_texture_kit` into `~/.config/blender/<ver>/extensions/user_default/`.
User guide: `/mnt/data/Hobbies/Mass Effect Stuff/MELE/BlenderPaint/TUTORIAL.md`.

Known limits: lighting fit is experimental (BioWare's baked shading isn't readable from the normal map on
Miranda's suit); unpainted normal maps round-trip with ~3° error through Ucupaint, which is why untouched
channels are copied instead of re-baked; eyes/lashes/visors are preview-only (game shader, no paint stack).
