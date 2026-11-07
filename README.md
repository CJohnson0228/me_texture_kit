# ME Texture Kit (Blender add-on)

Substance-style texturing of Mass Effect LE (LE2/LE3) characters in Blender 4.2+/5.x on top of Ucupaint.

- **Import**: game → character → outfit (texture-creator catalog); `m3m-apply character-export` pulls the LE meshes
  (.glb), every texture at full size and each slot's master-material layout.
- **Stacks**: one Ucupaint channel per *game* channel, named by its measured role (`data/roles_LE*.json`, from
  `tools/shader-survey`), an `Originals` folder (one layer per channel; normal split into Forms + Detail so that
  RNM(forms, detail) == original), Height paired with Normal.
- **Game Preview** shader: wrap diffuse (scatter mask), two-colour sky + ambient, Phong highlight, sky-gradient
  reflection, glow; rig = `ME Key Light` arrow + sky/ambient colours (depsgraph handler keeps the direction live).
- **Baked Lighting**: Cycles-bakes the rig through the painted normals into an Overlay layer (0.5 = neutral).
- **Export**: bakes only channels that non-Originals layers touch, packs into the game layout at the texture's
  size (untouched channels bit-exact), writes TGAs + a texture-creator project.

Dev install: symlink `blender/me_texture_kit` into `~/.config/blender/<ver>/extensions/user_default/`.
User guide: `/mnt/data/Hobbies/Mass Effect Stuff/MELE/BlenderPaint/TUTORIAL.md`.

Known limits: lighting fit is experimental (BioWare's baked shading isn't readable from the normal map on
Miranda's suit); unpainted normal maps round-trip with ~3° error through Ucupaint, which is why untouched
channels are copied instead of re-baked; eyes/lashes/visors are preview-only.
