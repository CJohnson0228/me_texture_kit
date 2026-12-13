#!/usr/bin/env python3
"""Cross-check the Blender shader generator's IR (me_texture_kit/dxir.py) against dxsim for every master.

usage: test_dxir.py <reference dir> <shaders_<game>.json>
"""
import json, sys, importlib.util, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import dxsim, analyze  # noqa
spec = importlib.util.spec_from_file_location("dxir", Path(__file__).parents[2] / "me_texture_kit/dxir.py")
dxir = importlib.util.module_from_spec(spec); spec.loader.exec_module(dxir)

root, packs = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
slots = json.loads((root / "slots.json").read_text()) if (root / "slots.json").exists() else {}
N = 512
rng = np.random.default_rng(3)
def unit(n, zmin):
    v = rng.normal(size=(n, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True); v[:, 2] = np.abs(v[:, 2]) * (1 - zmin) + zmin; v /= np.linalg.norm(v, axis=1, keepdims=True); return v.astype(np.float32)
INP = {"L": unit(N, -0.6), "V": unit(N, 0.1), "Sky": unit(N, -1.0), "Tw": unit(N, -1), "Nw": unit(N, -1)}
INP["uv"] = rng.uniform(0, 1, (N, 2)).astype(np.float32)
ENG = {"Key": [1.0, 0.95, 0.9], "Upper": [0.5, 0.55, 0.6], "Lower": [0.2, 0.18, 0.15], "Ambient": [0.1, 0.1, 0.12]}

def ir_input(name):
    if name == "Nsign": return np.ones(N, np.float32)
    pre, lane = name.split(".")
    i = "xyzw".index(lane)
    if pre in ENG: return np.full(N, ENG[pre][i], np.float32)
    return INP[pre][:, i]

def tex(name, kind, x, y, z=0.0):
    h = (abs(hash(name)) % 997) / 997.0
    x = np.broadcast_to(np.asarray(x, np.float32), (N,)); y = np.broadcast_to(np.asarray(y, np.float32), (N,)); z = np.broadcast_to(np.asarray(z, np.float32), (N,))
    ch = [0.5 + 0.45 * np.sin(6.0 * x * (k + 1) + 4.0 * y + 3.0 * z + h * 10 + k) for k in range(4)]
    return np.stack(ch, 1).astype(np.float32)

stats = collections.Counter(); worst = []
unknown = collections.Counter(); nodes = []
for master, pack in packs.items():
    try:
        b = dxir.Binding(pack, {}, {})
    except dxir.Unsupported as e:
        stats["unsupported"] += 1; print("UNSUPPORTED", master, e); continue
    for u in b.unknown: unknown[u] += 1
    nodes.append(len(dxir.reachable(b.ir, b.roots())))
    for p, out in b.out.items():
        ps = pack[p]
        cbmap = {(s, r, c): (n, e) for s, r, c, n, e in ps["cb"]}
        sem_map = dxir.SEMANTICS[p]
        cbf = b._cb(cbmap)
        def cb(label, slot, reg):
            vals = []
            for c in range(4):
                v = cbf(slot, reg, c)
                if isinstance(v, dxir.Ref):
                    nm = b.ir.nodes[int(v)][1][0]; v = float(ir_input(nm)[0])
                vals.append(v)
            return np.array(vals, np.float32)
        def inputs(sem):
            if sem.startswith("SV_IsFrontFace"): return np.full((N, 4), np.frombuffer(b"\xff\xff\xff\xff", np.float32)[0], np.float32)
            if sem.startswith("COLOR"): return np.ones((N, 4), np.float32)
            pre = sem_map.get(sem)
            if pre is None: return np.zeros((N, 4), np.float32)
            if pre == "uv": return np.concatenate([INP["uv"], np.zeros((N, 2), np.float32)], 1)
            w = np.ones((N, 1), np.float32) if pre in ("L", "V", "Sky", "Nw") else np.zeros((N, 1), np.float32)
            return np.concatenate([INP[pre], w], 1)
        def dtex(name, kind, coords):
            return tex(name, kind, coords[:, 0], coords[:, 1], coords[:, 2] if kind == "cube" else 0.0)
        sig = {int(k): v for k, v in ps["sig"].items()}
        sim = dxsim.Sim(ps["asm"], sig, N, inputs, cb, dtex)
        try:
            o = sim.run()["o0"]
        except dxsim.Unsupported as e:
            stats[p + " ref-unsupported"] += 1; print("  dxsim can't run", master, p, e); continue
        ref = np.nan_to_num(o[:, :3]); refd = sim.discard
        got = dxir.evaluate(b.ir, list(out["rgb"]) + [out["discard"]], ir_input, tex)
        g = np.nan_to_num(np.stack([np.broadcast_to(np.asarray(v, np.float32), (N,)) for v in got[:3]], 1))
        gd = np.broadcast_to(np.asarray(got[3]), (N,)) != 0
        keep = ~refd
        err = float(np.max(np.abs(g[keep] - ref[keep]) / (np.abs(ref[keep]) + 0.05))) if keep.any() else 0.0
        derr = float(np.mean(gd != refd))
        stats[p + (" ok" if err < 1e-3 and derr == 0 else " MISMATCH")] += 1
        worst.append((err, derr, p, master))
print(stats); print("unknown inputs/cb:", unknown.most_common())
print("reachable IR nodes: median", int(np.median(nodes)), "max", max(nodes))
for w in sorted(worst, reverse=True)[:8]: print("  %.2e %.3f %s %s" % w)
