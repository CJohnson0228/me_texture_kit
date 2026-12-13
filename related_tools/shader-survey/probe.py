#!/usr/bin/env python3
"""Classify texture-channel roles by running the game's shaders (dxsim) and measuring responses.

For each master: run the directional-light pixel shader and the sky/ambient base-pass shader in tangent
space (flat geometry normal +Z) over a grid of light directions L (including behind the surface) and camera
directions V, with random texture values. Each texture channel is nudged by ±h and the change in output
luminance is analysed:

  depends on V, linear in the channel         -> spec          (highlight strength)
  depends on V, non-linear (exponent-like)    -> gloss         (highlight tightness)
  scales with the cubemap value               -> reflection    (cubemap mask)
  independent of V, lit side only             -> diffuse
  responds while the light is behind (N.L<0)  -> wrap/scatter  (soft light wrap)
  base pass, responds with sky/ambient off    -> emissive
  changes output alpha or discards pixels     -> opacity
Normal maps are found by the x*2-1 unpack (roles.py) and not probed.

usage: probe.py <survey dir>      writes <survey dir>/probed.json, then analyze.py --roles uses it
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import analyze      # noqa: E402
import dxsim        # noqa: E402
import roles as R   # noqa: E402

LIGHT = analyze.LIGHT
BASE_SKY = analyze.BASE

ENGINE = {
    "LightColor": [1, 1, 1, 0], "LightColorAndFalloffExponent": [1, 1, 1, 2],
    "UpperSkyColor": [0.6, 0.6, 0.6, 0], "LowerSkyColor": [0.3, 0.3, 0.3, 0],
    "AmbientColorAndSkyFactor": [0.15, 0.15, 0.15, 1], "WrapLightingParameters": [1, 1, 1, 1],
    "ScreenPositionScaleBias": [1, 1, 0, 0],
}


def grid(B=12, NL=14, NV=10, seed=1):
    rng = np.random.default_rng(seed)

    def dirs(n, zmin):
        z = np.linspace(1.0, zmin, n)
        phi = rng.uniform(0, 2 * np.pi, n)
        r = np.sqrt(np.clip(1 - z * z, 0, 1))
        return np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)

    L = dirs(NL, -0.7)
    V = dirs(NV, 0.15)
    b, l, v = np.meshgrid(np.arange(B), np.arange(NL), np.arange(NV), indexing="ij")
    return rng, B, NL, NV, b.ravel(), L[l.ravel()], V[v.ravel()]


class Probe:
    def __init__(self, root: Path, master: dict, slot_params: dict):
        self.root = root
        self.stem = master["shaderStem"]
        self.tex_names, self.vec_names, self.scal_names = analyze.read_uniforms(root / "shaders" / f"{self.stem}.uniforms.txt")
        self.params = slot_params
        self.rng, self.B, self.NL, self.NV, self.bi, self.L, self.V = grid()
        self.N = len(self.bi)
        base_vals = self.rng.uniform(0.15, 0.85, (self.B, 32, 4)).astype(np.float32)
        self.tex_base = {}
        self.tex_vals = lambda name: base_vals[self.bi, self._tex_index(name)]
        self.cube_level = 0.5
        self.sky = 1.0

    _ti = {}

    def _tex_index(self, name):
        return self._ti.setdefault(name, len(self._ti) % 32)

    def cb_value(self, cbvars, slot, reg):
        out = np.zeros(4, np.float32)
        for c in range(4):
            e = cbvars.get((slot, reg, c))
            if not e:
                continue
            name, elem = e
            m = re.match(r"UniformPixelVector_(\d+)$", name)
            if m:
                i = int(m.group(1))
                pname = self.vec_names[i] if i < len(self.vec_names) else None
                val = self.params.get("vectors", {}).get(pname) if pname else None
                val = (list(val) + [1, 1, 1, 1])[:4] if val else [0.5, 0.5, 0.5, 1]
                out[c] = val[elem % 4]
                continue
            m = re.match(r"UniformPixelScalar(s?)_(\d+)$", name)
            if m:
                i = int(m.group(2)) * 4 + elem % 4 if m.group(1) else int(m.group(2))   # LE3 packs 4 per float4, LE2 one each
                pname = self.scal_names[i] if i < len(self.scal_names) else None
                val = self.params.get("scalars", {}).get(pname) if pname else None
                out[c] = 0.5 if val is None else val
                continue
            if "Matrix" in name:
                out[c] = 1.0 if (elem // 4) == (elem % 4) else 0.0
                continue
            if name in ("UpperSkyColor", "LowerSkyColor"):
                out[c] = ENGINE[name][elem % 4] * self.sky
                continue
            if name == "AmbientColorAndSkyFactor":
                out[c] = ENGINE[name][elem % 4] * (self.sky if elem % 4 < 3 else 1)
                continue
            if name in ENGINE:
                out[c] = ENGINE[name][elem % 4]
        return out

    def run(self, asm_path: Path, nudge=None, h=0.08):
        text = asm_path.read_text()
        dx = asm_path.with_suffix(".dxbc")
        dx = self.root / "shaders" / dx.name
        sig = dxsim.isgn(dx.read_bytes())
        bindings, cbvars = analyze.rdef(dx.read_bytes())
        N = self.N

        def inputs(sem):
            if sem in ("TEXCOORD4", "TEXCOORD5"):
                return np.concatenate([self.L, np.ones((N, 1))], 1).astype(np.float32)
            if sem == "TEXCOORD6":
                return np.concatenate([self.V, np.ones((N, 1))], 1).astype(np.float32)
            if sem == "TEXCOORD10":
                return np.tile(np.float32([1, 0, 0, 0]), (N, 1))
            if sem == "TEXCOORD11":
                return np.tile(np.float32([0, 0, 1, 1]), (N, 1))
            if sem == "TEXCOORD7":
                return np.tile(np.float32([0, 0, 1, 1]), (N, 1))
            if sem.startswith("SV_IsFrontFace"):
                return np.full((N, 4), np.frombuffer(b"\xff\xff\xff\xff", np.float32)[0], np.float32)
            if sem.startswith("COLOR"):
                return np.ones((N, 4), np.float32)
            return np.tile(np.float32([0.5, 0.5, 0, 1]), (N, 1))

        def tex(name, kind, coords):
            if kind == "cube" or "cube" in name.lower():
                return np.full((N, 4), self.cube_level, np.float32)
            if name == "LightAttenuationTexture" or name.startswith("t"):
                return np.ones((N, 4), np.float32)
            if name in self.normals:
                return np.tile(np.float32([0.5, 0.5, 1.0, 1.0]), (N, 1))
            v = self.tex_vals(name).copy()
            if nudge and nudge[0] == name:
                ci = "rgba".index(nudge[1])
                if len(nudge) > 3 and nudge[3] is not None:
                    v[:, ci] = nudge[3]
                v[:, ci] = np.clip(v[:, ci] + nudge[2] * h, 0, 1)
            return v

        def cb(label, slot, reg):
            return self.cb_value(cbvars, slot, reg)

        def resname(slot):
            return bindings.get(("t", slot), f"t{slot}")

        sim = dxsim.Sim(text, sig, N, inputs, cb, tex)
        o = sim.run()
        o0 = o.get("o0", np.zeros((N, 4), np.float32))
        y = np.nan_to_num(o0[:, :3].mean(1))
        a = np.nan_to_num(o0[:, 3])
        return y, a, sim.discard

    def deriv(self, asm, name, ch, h=0.08, level=None):
        yp, ap, dp = self.run(asm, (name, ch, +1, level), h)
        ym, am, dm = self.run(asm, (name, ch, -1, level), h)
        return (yp - ym) / (2 * h), (ap - am) / (2 * h), (dp != dm), yp, ym

    def classify(self, labeled: Path):
        light = labeled / f"{self.stem}.{LIGHT}.asm"
        base = labeled / f"{self.stem}.{BASE_SKY}.asm"
        if not base.exists():
            base = labeled / f"{self.stem}.TBasePassPixelShaderFNoLightMapPolicyNoSkyLight.asm"
        used = {}
        self.normals = set()
        for p in (light, base):
            if not p.exists():
                continue
            tr = R.trace(p.read_text())
            for name, chans in tr.items():
                for ch, roles in chans.items():
                    used.setdefault(name, set()).add(ch)
                    if "normal" in roles:
                        self.normals.add(name)
        traced_gloss, tint = set(), {}
        if light.exists():
            for name, chans in R.trace(light.read_text()).items():
                for ch, rl in chans.items():
                    if "gloss" in rl:
                        traced_gloss.add((name, ch))
                    cols = [r[3:] for r in rl if r.startswith("xV:") and re.search(r"col|tint", r, re.I)
                            and not re.search(r"spec|emis|cube|selection|scatter", r, re.I)]
                    if cols:
                        tint[(name, ch)] = cols
        result = {}
        shape = (self.B, self.NL, self.NV)
        Lz = self.L[:, 2].reshape(shape)
        for name, chans in sorted(used.items()):
            if name in self.normals:
                result[name] = {c: "normal" for c in sorted(chans)}
                continue
            for ch in sorted(chans):
                roles = set()
                if light.exists():
                    self.cube_level = 0.0
                    d0, a0, dis0, yp0, ym0 = self.deriv(light, name, ch)
                    self.cube_level = 1.0
                    d1, a1, dis1, _, _ = self.deriv(light, name, ch)
                    self.cube_level = 0.5
                    scale = max(np.abs(d0).mean(), np.abs(d1).mean(), 1e-9)
                    if np.abs(d1 - d0).mean() > 0.15 * scale and np.abs(d1).mean() > 1e-4:
                        roles.add("reflection")
                    d = d0.reshape(shape)
                    mag = np.abs(d).mean()
                    if mag > 1e-4:
                        # Highlight terms depend on light and camera jointly (peak at the mirror angle);
                        # diffuse, even when tinted by a camera-only fresnel term, factorises as f(L)*g(V).
                        sep = []
                        for b in range(self.B):
                            sv = np.linalg.svd(d[b], compute_uv=False)
                            if sv[0] > 1e-6:
                                sep.append(sv[1] / sv[0])
                        joint = float(np.median(sep)) if sep else 0.0
                        lo, _, _, _, _ = self.deriv(light, name, ch, h=0.05, level=0.3)
                        hi, _, _, _, _ = self.deriv(light, name, ch, h=0.05, level=0.7)
                        nonlin = np.abs(hi - lo).mean() / (0.5 * (np.abs(hi).mean() + np.abs(lo).mean()) + 1e-9)
                        # light-direction profile, averaged over camera/texture: diffuse grows with N.L,
                        # a wrap/scatter mask's effect grows as the light goes behind the surface
                        prof = np.abs(d).mean(axis=(0, 2))
                        lz = self.L.reshape(shape)[0, :, 0, 2] if False else Lz[0, :, 0]
                        corr = float(np.corrcoef(prof, lz)[0, 1]) if prof.std() > 1e-9 else 0.0
                        signed = d.mean(axis=(0, 2))
                        back_effect = np.abs(signed[lz < -0.15]).mean() if (lz < -0.15).any() else 0.0
                        if joint > 0.12:
                            roles.add("gloss" if nonlin > 0.3 else "spec")
                        elif corr < -0.3 and back_effect > 1e-4:
                            roles.add("wrap/scatter")
                        else:
                            roles.add("diffuse")
                    if np.abs(a0).mean() > 1e-4 or dis0.any():
                        roles.add("opacity")
                if base.exists():
                    self.sky = 0.0
                    db, ab, disb, _, _ = self.deriv(base, name, ch)
                    self.sky = 1.0
                    dbs, _, _, _, _ = self.deriv(base, name, ch)
                    if np.abs(db).mean() > 1e-4:
                        roles.add("emissive")
                    elif np.abs(dbs).mean() > 1e-4 and not roles:
                        roles.add("diffuse(ambient)")
                    if np.abs(ab).mean() > 1e-4 or disb.any():
                        roles.add("opacity")
                if (name, ch) in tint and roles & {"diffuse", "spec", "gloss"}:
                    # a mask that picks a colour parameter (customisable tint regions)
                    roles -= {"diffuse", "spec", "gloss"}
                    cols = sorted(set(tint[(name, ch)]))
                    roles.add("diffuse-gray(tinted)" if len(cols) > 2 else "tint-mask(" + ",".join(cols) + ")")
                elif (name, ch) in traced_gloss:
                    roles -= {"spec", "diffuse"}
                    roles.add("gloss")
                result.setdefault(name, {})[ch] = "+".join(sorted(roles)) if roles else "unused"
        return result


def main():
    root = Path(sys.argv[1])
    survey = json.loads((root / "survey.json").read_text())
    masters = json.loads((root / "masters.json").read_text())
    # parameter sets from up to 4 different slots per master (a zero setting can switch a channel off)
    reps = {}
    for pkg in survey["packages"]:
        for mesh in pkg.get("meshes", []):
            for slot in mesh.get("slots", []):
                m = slot.get("master")
                if not m:
                    continue
                lst = reps.setdefault(m, [])
                key = json.dumps([slot.get("scalars"), slot.get("vectors")], sort_keys=True)
                if len(lst) < 4 and key not in [k for k, _ in lst]:
                    lst.append((key, slot))
    out, errors = {}, {}
    for i, m in enumerate(masters):
        if not m.get("shaderStem"):
            continue
        try:
            merged = {}
            for _, slot in reps.get(m["master"], [(None, {})]) or [(None, {})]:
                res = Probe(root, m, slot).classify(root / "labeled")
                for name, chans in res.items():
                    for ch, role in chans.items():
                        cur = set(merged.setdefault(name, {}).get(ch, "").split("+")) - {""}
                        cur |= set(role.split("+"))
                        if len(cur) > 1:
                            cur.discard("unused")
                        merged[name][ch] = "+".join(sorted(cur))
            out[m["master"]] = merged
        except dxsim.Unsupported as e:
            errors[m["master"]] = f"unsupported: {e}"
        except Exception as e:  # noqa: BLE001
            errors[m["master"]] = f"{type(e).__name__}: {e}"
        print(f"\r[probe] {i + 1}/{len(masters)}", end="", flush=True)
    print()
    (root / "probed.json").write_text(json.dumps({"roles": out, "errors": errors}, indent=1))
    print(f"{len(out)} masters probed, {len(errors)} errors -> {root / 'probed.json'}")
    for k, v in list(errors.items())[:10]:
        print("  ", k.split(".")[-1], v[:140])


if __name__ == "__main__":
    main()
