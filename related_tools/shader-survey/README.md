# Shader survey

Works out what every texture channel of every character/gear material does in LE2/LE3, from the game's
own compiled shaders.

```sh
# 1. dump (helper, under wine): mesh slots -> master materials -> shaders
wine m3m-apply.exe material-survey --game LE2 --install-path <root> --packages-file LE2_packages.txt --out-dir <out>/LE2
# 2. label disassembly from the DXBC reflection data (texture/constant names)
python3 analyze.py <out>/LE2
# 3. run every master's shaders in dxsim and classify each channel by its measured response
python3 probe.py <out>/LE2
# 4. tables
python3 analyze.py <out>/LE2 --roles     # CHARACTERS.md, slots.json (every mesh slot)
python3 analyze.py <out>/LE2 --guide     # GUIDE.md (per character, one row per texture)
```

- `dxsim.py` — vectorised ps_5_0 interpreter (bit-exact integer/compare ops, masked branches).
- `probe.py` — tangent-space light/camera grid, ±nudges per channel. Roles: diffuse, spec, gloss,
  reflection, wrap/scatter, emissive, opacity, tint-mask; normals via the x*2-1 unpack.
- `roles.py` — static taint tracer; used for normal detection, gloss inputs, and tint colour links.

Validated by hand against HMF_Miranda_MASTER_MAT (LE2), Kaiden_Master (LE3), TNT_ARM_MASTER_MAT (LE2).
Output used by the planned Blender add-on: /mnt/data/Hobbies/Mass Effect Stuff/MELE/BlenderPaint/reference
