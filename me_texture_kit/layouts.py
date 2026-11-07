"""Material slot → paint channels.

Uses the measured channel roles (data/roles_<game>.json, from tools/shader-survey) to turn each game texture
into Ucupaint channels named for what they do, and remembers how to pack them back into game textures.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).parent / "data"

ROLE_WORDS = {
    "diffuse": "Colour", "diffuse(ambient)": "Colour", "diffuse-gray(tinted)": "Tint Base",
    "spec": "Highlight", "gloss": "Gloss", "reflection": "Reflection", "emissive": "Glow",
    "wrap/scatter": "Wrap", "opacity": "Opacity", "normal": "Normal",
}
# Shared engine textures: overriding them would change every character that uses them.
SHARED_RE = re.compile(r"^BIOG_Humanoid_MASTER_MTR_R\.|GBL_Noise|\.Cube\.|_Cube$", re.I)


@lru_cache(None)
def roles(game):
    p = DATA / f"roles_{game}.json"
    return json.loads(p.read_text()) if p.exists() else {}


@lru_cache(None)
def _roles_lower(game):
    return {k.lower(): v for k, v in roles(game).items()}


COLOUR_FIRST = ("normal", "diffuse", "diffuse(ambient)", "diffuse-gray(tinted)", "spec", "gloss", "reflection",
                "emissive", "wrap/scatter", "opacity")
# alpha usually carries a mask; name it after the mask, not the colour it also touches
MASK_FIRST = ("normal", "opacity", "wrap/scatter", "emissive", "reflection", "gloss", "spec",
              "diffuse-gray(tinted)", "diffuse", "diffuse(ambient)")
SKIP_MASTER_RE = re.compile(r"EYE_|_EYE|LASH|Hologram|VSR_MASTER", re.I)


def primary_role(role_str, channel="r"):
    """'reflection+spec' → the role that names the channel (first in priority order)."""
    rs = set(role_str.split("+"))
    for r in (MASK_FIRST if channel == "a" else COLOUR_FIRST):
        if r in rs:
            return r
    if any(r.startswith("tint-mask") for r in rs):
        return "tint"
    return None


def short(tex_ifp):
    return tex_ifp.split(".")[-1]


def plan_slot(game, slot):
    """
    Returns {
      "textures": [ { "param", "ifp", "file", "width", "height", "export", "shared",
                      "groups": [ {"channel": <ucupaint channel name>, "kind": RGB|VALUE|NORMAL,
                                   "src": "rgb"|"r"|..., "role": ...} ],
                      "keep": "ba"  (channels copied unchanged from the original) } ],
      "params": {scalars/vectors}, "master": name }
    """
    master_roles = roles(game).get(slot.get("master") or "") or _roles_lower(game).get((slot.get("master") or "").lower(), {})
    out = {"textures": [], "master": slot.get("master"), "scalars": slot.get("scalars", {}),
           "vectors": slot.get("vectors", {})}
    out["paintable"] = not SKIP_MASTER_RE.search(slot.get("master") or "")
    used_names = set()
    for param, info in slot.get("textures", {}).items():
        if info.get("class") != "Texture2D" or not info.get("file"):
            continue
        ch_roles = master_roles.get(param, {})
        tex = {
            "param": param, "ifp": info["ifp"], "file": info["file"], "width": info.get("fullWidth") or info.get("width"),
            "height": info.get("fullHeight") or info.get("height"), "export": info.get("export", True),
            "shared": bool(SHARED_RE.search(info["ifp"])), "format": info.get("format"), "srgb": info.get("srgb", True),
            "groups": [], "keep": "",
        }
        name = short(info["ifp"])
        prim = {c: primary_role(r, c) for c, r in ch_roles.items()}
        prim = {c: r for c, r in prim.items() if r}
        if any(r == "normal" for r in prim.values()):
            tex["groups"].append({"channel": "Normal" if "Normal" not in used_names else f"Normal · {name}",
                                  "kind": "NORMAL", "src": "".join(c for c in "rgb" if prim.get(c) == "normal") or "rg",
                                  "role": "normal"})
            tex["keep"] = "".join(c for c in "rgba" if c not in prim or prim[c] != "normal")
        else:
            rgb_roles = [prim.get(c) for c in "rgb"]
            if rgb_roles[0] and rgb_roles.count(rgb_roles[0]) == 3 and rgb_roles[0] in (
                    "diffuse", "diffuse(ambient)", "spec", "diffuse-gray(tinted)"):
                tex["groups"].append({"channel": f"{ROLE_WORDS[rgb_roles[0]]} · {name}", "kind": "RGB",
                                      "src": "rgb", "role": rgb_roles[0]})
                singles = "a"
            else:
                singles = "rgba"
            for c in singles:
                r = prim.get(c)
                if not r:
                    continue
                word = ROLE_WORDS.get(r, "Tint Mask" if r == "tint" else r)
                tex["groups"].append({"channel": f"{word} · {name} {c.upper()}", "kind": "VALUE", "src": c, "role": r})
            covered = "".join(g["src"] for g in tex["groups"])
            tex["keep"] = "".join(c for c in "rgba" if c not in covered)
        for g in tex["groups"]:
            used_names.add(g["channel"])
        out["textures"].append(tex)
    return out


def preview_constants(plan):
    """Best-effort shader constants for the Game Preview material from the slot's parameters."""
    s = {k.lower(): v for k, v in plan.get("scalars", {}).items()}
    v = {k.lower(): val for k, val in plan.get("vectors", {}).items()}

    def pick(d, *pats, default=None):
        for k, val in d.items():
            if any(re.search(p, k) for p in pats):
                return val
        return default

    scatter = pick(v, r"lightscattering", default=[0.0, 0.0, 0.0, 1.0]) or [0, 0, 0, 1]
    spec_col = pick(v, r"phong_spec_col", r"^spec_col", default=[1, 1, 1, 1]) or [1, 1, 1, 1]
    return {
        "gloss_scale": float(pick(s, r"spwr", r"^power$", default=100.0) or 100.0),
        "spec_scale": float(pick(s, r"spec_add", r"spec_scalar", default=1.0) or 1.0),
        "emissive_scale": float(pick(s, r"emis", default=1.0) or 1.0),
        "cube_intensity": float(pick(s, r"cubemap_intensity", r"cube", default=0.5) or 0.5),
        "scatter": [float(x) for x in (scatter + [0, 0, 0])[:3]],
        "spec_color": [float(x) for x in (spec_col + [1, 1, 1])[:3]],
    }
