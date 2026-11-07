#!/usr/bin/env python3
"""Import every companion outfit with the ME Texture Kit and render it — regression check for the generated
game shaders.

usage: batch_outfits.py [--games LE2,LE3] [--only REGEX] [--out DIR] [--keep-exports]

For each package from the texture creator's catalog: export it from the game (wine helper) into the cache,
build it in a fresh Blender (paint stacks + generated shaders), render a front view and record per-material
results. Writes <out>/<game>/<character>/<package>.png, <out>/report.json and <out>/REPORT.md.
"""
import argparse
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("helper", HERE.parent / "me_texture_kit" / "helper.py")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)

INNER = r'''
import bpy, json, sys, re
from pathlib import Path
import numpy as np
from bl_ext.user_default.me_texture_kit import build, lighting
game, pkg, export, work, png, rep = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_homefile(use_empty=True)
res = {"materials": []}
try:
    build.build_character(bpy.context, game, pkg, Path(export), Path(work))
except Exception as e:
    import traceback; traceback.print_exc()
    res["build_error"] = str(e)
for m in bpy.data.materials:
    if not m.get("me_tk_plan"):
        continue
    ng = bpy.data.node_groups.get(m.get("me_tk_shader") or "")
    plan = json.loads(m["me_tk_plan"])
    users = [o for o in bpy.data.objects if o.type == "MESH" and m.name in [x.name for x in o.data.materials if x]]
    visible = any(o.visible_get() for o in users)
    res["materials"].append({"name": m.name, "master": plan.get("master"), "error": m.get("me_tk_shader_error", ""),
                             "nodes": ng.get("me_tk_nodes") if ng else 0,
                             "unknown": list(ng.get("me_tk_unknown", [])) if ng else [], "visible": visible})
sc = bpy.context.scene
obs = [o for o in sc.objects if o.type == "MESH" and o.visible_get()]
if obs:
    dg = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in obs:
        from mathutils import Vector
        pts += [o.matrix_world @ Vector(c) for c in o.bound_box]
    lo = [min(p[i] for p in pts) for i in range(3)]
    hi = [max(p[i] for p in pts) for i in range(3)]
    cx, cz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2
    h = max(hi[2] - lo[2], (hi[0] - lo[0]) * 1.5)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
    cam.data.type = "ORTHO"; cam.data.ortho_scale = h * 1.08
    cam.location = (cx, lo[1] - 5.0, cz); cam.rotation_euler = (1.5708, 0, 0)
    cam.data.clip_end = 100
    sc.render.resolution_x, sc.render.resolution_y = 400, 600
    sc.render.engine = "BLENDER_EEVEE"
    sc.render.film_transparent = False
    w = sc.world or bpy.data.worlds.new("w"); sc.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes.get("Background")
    if bg: bg.inputs[0].default_value = (0.05, 0.05, 0.06, 1)
    sc.render.filepath = png
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(png)
    px = np.array(img.pixels[:], np.float32).reshape(img.size[1], img.size[0], 4)[..., :3]
    fg = np.abs(px - np.array([0.05, 0.05, 0.06]) ** (1 / 2.2)).sum(-1) > 0.03
    lum = px.mean(-1)[fg] if fg.any() else np.zeros(1)
    res["image"] = {"coverage": float(fg.mean()), "mean": float(lum.mean()), "white": float((lum > 0.95).mean()),
                    "black": float((lum < 0.02).mean())}
Path(rep).write_text(json.dumps(res))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="LE2,LE3")
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=str(helper.DEFAULT_WORKSPACE / "reference" / "renders"))
    ap.add_argument("--keep-exports", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = helper.CACHE / "blender_batch"
    inner = cache / "inner.py"
    cache.mkdir(parents=True, exist_ok=True)
    inner.write_text(INNER)
    report_p = out / "report.json"
    report = json.loads(report_p.read_text()) if report_p.exists() else {}
    for game in a.games.split(","):
        for char, pkgs in helper.characters(game):
            for p in pkgs:
                key = f"{game}/{p['file']}"
                if a.only and not re.search(a.only, key):
                    continue
                if key in report and report[key].get("done"):
                    continue
                tag = p["name"] + (f"@{p['dlc']}" if p.get("dlc") else "")
                safe_char = re.sub(r"[^A-Za-z0-9]+", "_", char)
                png = out / game / safe_char / f"{tag}.png"
                png.parent.mkdir(parents=True, exist_ok=True)
                exp = cache / game / tag / "export"
                work = cache / game / tag / "work"
                entry = {"game": game, "character": char, "package": p["file"], "tag": tag, "png": str(png)}
                t0 = time.time()
                try:
                    if not (exp / "materials.json").exists():
                        helper.export_character(game, p["file"], exp)
                    entry["export_s"] = round(time.time() - t0, 1)
                    rj = cache / game / tag / "result.json"
                    t1 = time.time()
                    r = subprocess.run(["blender", "-b", "--python", str(inner), "--", game, p["file"], str(exp),
                                        str(work), str(png), str(rj)], capture_output=True, text=True, timeout=1800)
                    entry["build_s"] = round(time.time() - t1, 1)
                    if rj.exists():
                        entry.update(json.loads(rj.read_text()))
                    else:
                        entry["build_error"] = (r.stderr or r.stdout)[-2000:]
                    errs = [l for l in (r.stdout + r.stderr).splitlines() if "Traceback" in l or "Error" in l]
                    if errs:
                        entry["log_errors"] = errs[-10:]
                except Exception as e:  # noqa: BLE001
                    entry["build_error"] = str(e)
                entry["done"] = True
                report[key] = entry
                report_p.write_text(json.dumps(report, indent=1))
                if not a.keep_exports:
                    shutil.rmtree(cache / game / tag, ignore_errors=True)
                bad = [m["name"] for m in entry.get("materials", []) if m.get("error")]
                img = entry.get("image", {})
                print(f"{key}: {time.time() - t0:.0f}s, {len(entry.get('materials', []))} materials, "
                      f"shader errors {len(bad)}, white {img.get('white', 0):.2f} {entry.get('build_error', '')[:200]}",
                      flush=True)
    write_md(report, out)


def write_md(report, out):
    lines = ["# ME Texture Kit — batch import report", "",
             "| Game | Character | Package | Materials | Shader errors | White px | Black px | Render |",
             "|---|---|---|---|---|---|---|---|"]
    for k, e in sorted(report.items()):
        mats = e.get("materials", [])
        errs = [m for m in mats if m.get("error")]
        img = e.get("image", {})
        rel = Path(e["png"]).relative_to(out) if e.get("png") else ""
        lines.append(f"| {e['game']} | {e['character']} | {e['tag']} | {len(mats)} | "
                     f"{len(errs)}{' ⚠ ' + e['build_error'][:60] if e.get('build_error') else ''} | "
                     f"{img.get('white', 0):.2f} | {img.get('black', 0):.2f} | [png]({rel}) |")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
