"""Bridge to the mod manager: settings, the wine helper (m3m-apply.exe) and the texture catalog."""
import configparser
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

HOME = Path.home()
APP_DIR = HOME / ".local/opt/linux_mele_mod_manager"
WINEPREFIX = HOME / ".local/share/linux_mele_mod_manager/wineprefix"
CACHE = HOME / ".cache/linux_mele_mod_manager"
APP_CONF = HOME / ".config/melemm/linux_melemm.conf"
DEFAULT_WORKSPACE = Path("/mnt/data/Hobbies/Mass Effect Stuff/MELE/BlenderPaint")

# Package codenames → names people know (same table as the texture creator).
NAMES = {
    "Vixen": "Miranda", "Leading": "Jacob", "Professor": "Mordin", "Convict": "Jack",
    "Mystic": "Samara / Morinth", "Assassin": "Thane", "Geth": "Legion", "Thief": "Kasumi",
    "Veteran": "Zaeed", "Marine": "James", "Prothean": "Javik",
}


class HelperError(RuntimeError):
    pass


def app_settings():
    """installPath / modsLibraryPath from the mod manager's settings."""
    out = {}
    if APP_CONF.exists():
        cp = configparser.ConfigParser(interpolation=None)
        cp.read(APP_CONF)
        for k in ("installPath", "modsLibraryPath"):
            v = cp.get("General", k, fallback="")
            if v:
                out[k] = v
    return out


def helper_exe(prefs=None):
    cands = []
    if prefs and getattr(prefs, "helper_path", ""):
        cands.append(Path(prefs.helper_path))
    cands += [APP_DIR / "m3m-apply.exe",
              Path("/mnt/projects/CPP_Projects/linux_mele_mod_manager/helper/m3m-apply/publish/m3m-apply.exe")]
    for c in cands:
        if c.exists():
            return c
    raise HelperError("m3m-apply.exe not found — install the mod manager (tools/install-desktop.sh)")


def game_root(prefs=None):
    if prefs and getattr(prefs, "game_path", ""):
        return prefs.game_path
    p = app_settings().get("installPath")
    if not p:
        raise HelperError("Game install path unknown — set it in the mod manager or the add-on preferences")
    return p


def run(args, prefs=None, timeout=1800):
    wine = shutil.which("wine") or shutil.which("wine64")
    if not wine:
        raise HelperError("wine not found")
    env = dict(os.environ, WINEPREFIX=str(WINEPREFIX), WINEDEBUG="-all", WINEDLLOVERRIDES="mscoree,mshtml=")
    p = subprocess.run([wine, str(helper_exe(prefs)), *args], env=env, capture_output=True, text=True,
                       timeout=timeout)
    if p.returncode != 0:
        m = re.search(r"FATAL: (?:[\w.]+Exception: )?(.*)", p.stderr + p.stdout)
        raise HelperError(m.group(1) if m else (p.stderr or p.stdout)[-800:])
    return p.stdout


# ------------------------------------------------------------------ catalog
def catalog(game, prefs=None):
    """Texture-creator catalog (builds it with the helper if missing)."""
    idx = CACHE / game / "index.json"
    if not idx.exists():
        idx.parent.mkdir(parents=True, exist_ok=True)
        run(["texture-index", "--game", game, "--install-path", game_root(prefs), "--out", str(idx)], prefs)
    return json.loads(idx.read_text())


def characters(game, prefs=None):
    """[(display, [package files])] for henchman/companion packages."""
    groups = {}
    for p in catalog(game, prefs)["packages"]:
        m = re.match(r"BioH_(?:END_)?([A-Za-z]+)_(\d+|CitSim)", p["name"])
        if not m or not p.get("textures"):
            continue
        groups.setdefault(NAMES.get(m.group(1), m.group(1)), []).append(p)
    return sorted(groups.items())


def outfit_label(pkg):
    name = pkg["name"]
    m = re.match(r"BioH_(END_)?[A-Za-z]+_(\d+|CitSim)(_\w+)?", name)
    if not m:
        return name
    label = "Citadel DLC" if m.group(2) == "CitSim" else f"Outfit {m.group(2)}"
    if m.group(1):
        label += " (end-game)"
    if m.group(3):
        label += f" {m.group(3)[1:]}"
    if pkg.get("dlc"):
        label += f" · {pkg['dlc']}"
    return label


def export_character(game, package_file, out_dir, prefs=None):
    """Runs character-export → out_dir/{character.glb, materials.json, textures/}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meshes = list_meshes(game, package_file, prefs)
    # skip collision/naked-placeholder meshes that sit in every henchman package
    keep = [m for m in meshes if not re.search(r"\.(?:CBT|NKD)_|_NKD|IVS_", m)]
    run(["character-export", "--game", game, "--install-path", game_root(prefs), "--package", package_file,
         "--out-dir", str(out_dir), "--mesh", ",".join(keep or meshes)], prefs)
    return out_dir


def list_meshes(game, package_file, prefs=None):
    out = run(["character-export", "--game", game, "--install-path", game_root(prefs), "--package", package_file,
               "--out-dir", str(CACHE / "tmp"), "--list"], prefs)
    return [l[5:].strip() for l in out.splitlines() if l.startswith("MESH ")]
