#!/usr/bin/env python3
"""Pack each master's light + base-pass pixel shaders for the Blender add-on's shader generator.

usage: pack_shaders.py <survey dir> <out json>
   e.g. pack_shaders.py ".../BlenderPaint/reference/LE2" blender/me_texture_kit/data/shaders_LE2.json

Per master: {"light": pass, "base": pass, "uniforms": {"vec": [expr], "scal": [expr], "tex": {i: name}}}
  pass = {"variant", "asm" (labeled, dcl lines dropped except cube declarations), "sig" {reg: semantic},
          "cb" [[slot, reg, comp, var name, element]]}
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import analyze      # noqa: E402
import dxsim        # noqa: E402

LIGHT = ["TLightPixelShaderFDirectionalLightPolicyFNoStaticShadowingPolicy"]
BASE = ["TBasePassPixelShaderFNoLightMapPolicySkyLight", "TBasePassPixelShaderFNoLightMapPolicyNoSkyLight"]


def pack_pass(root, stem, variants):
    for v in variants:
        asm = root / "labeled" / f"{stem}.{v}.asm"
        dx = root / "shaders" / f"{stem}.{v}.dxbc"
        if not asm.exists() or not dx.exists():
            continue
        data = dx.read_bytes()
        _bind, cbvars = analyze.rdef(data)
        lines = [l for l in asm.read_text().splitlines()
                 if l.strip() and (not l.strip().startswith("dcl_") or l.strip().startswith("dcl_resource_texturecube"))]
        return {
            "variant": v,
            "asm": "\n".join(lines),
            "sig": {str(k): s for k, s in dxsim.isgn(data).items()},
            "cb": [[s, r, c, n, e] for (s, r, c), (n, e) in sorted(cbvars.items())],
        }
    return None


def uniforms(path):
    out = {"vec": [], "scal": [], "tex": {}}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        m = re.match(r"(\w+)\[(\d+)\] (.*)", line)
        if not m:
            continue
        kind, idx, expr = m.group(1), int(m.group(2)), m.group(3)
        if kind == "Pixel2DTexture":
            pm = re.match(r"\w*?Parameter\(([^,)]+)", expr)
            out["tex"][str(idx)] = pm.group(1) if pm else expr
        elif kind == "PixelVector":
            out["vec"].append(expr)
        elif kind == "PixelScalar":
            out["scal"].append(expr)
    return out


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    masters = json.loads((root / "masters.json").read_text())
    packed = {}
    for m in masters:
        stem = m.get("shaderStem")
        if not stem:
            continue
        light = pack_pass(root, stem, LIGHT)
        base = pack_pass(root, stem, BASE)
        if not light and not base:
            continue
        packed[m["master"]] = {"light": light, "base": base,
                               "uniforms": uniforms(root / "shaders" / f"{stem}.uniforms.txt")}
    out.write_text(json.dumps(packed, separators=(",", ":")))
    print(f"{len(packed)} masters -> {out} ({out.stat().st_size // 1024} KiB)")


if __name__ == "__main__":
    main()
