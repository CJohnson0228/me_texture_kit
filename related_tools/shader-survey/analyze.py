#!/usr/bin/env python3
"""Label and summarize the shader survey produced by `m3m-apply material-survey`.

For every master material in <survey>/masters.json:
  * parse each .dxbc's RDEF chunk (resource bindings + constant-buffer variables)
  * rewrite the matching .asm with names: t2 -> Diff_Stack, cb0[16] -> MaterialVector[1]=SkinLightScattering...
  * record which channels of each texture parameter every shader reads
Writes <survey>/labeled/<master>.<shader>.asm and <survey>/channels.json + REFERENCE.md.

usage: analyze.py <survey dir>
"""
import json
import re
import struct
import sys
from pathlib import Path


# ---------------------------------------------------------------- DXBC / RDEF
def rdef(data: bytes):
    """Return (bindings {(kind, slot): name}, cbvars {(cb_slot, register): [(name, comp, size)]})."""
    if data[:4] != b"DXBC":
        return {}, {}
    count = struct.unpack_from("<I", data, 28)[0]
    offs = struct.unpack_from(f"<{count}I", data, 32)
    chunk = None
    for o in offs:
        if data[o:o + 4] == b"RDEF":
            size = struct.unpack_from("<I", data, o + 4)[0]
            chunk = data[o + 8:o + 8 + size]
            break
    if chunk is None:
        return {}, {}

    def cstr(off):
        end = chunk.index(b"\0", off)
        return chunk[off:end].decode("latin-1")

    cb_count, cb_off, bind_count, bind_off = struct.unpack_from("<4I", chunk, 0)
    is_rd11 = chunk[28:32] == b"RD11"
    bindings = {}
    cb_slot_by_name = {}
    for i in range(bind_count):
        name_o, typ, _ret, _dim, _ns, bind_pt, bind_cnt, _fl = struct.unpack_from("<8I", chunk, bind_off + i * 32)
        name = cstr(name_o)
        kind = {0: "cb", 2: "t", 3: "s"}.get(typ, f"r{typ}")
        for k in range(bind_cnt):
            bindings[(kind, bind_pt + k)] = name if bind_cnt == 1 else f"{name}[{k}]"
        if kind == "cb":
            cb_slot_by_name[name] = bind_pt
    cbvars = {}
    var_size = 40 if is_rd11 else 24
    for i in range(cb_count):
        name_o, var_count, var_off, _size, _fl, _typ = struct.unpack_from("<6I", chunk, cb_off + i * 24)
        slot = cb_slot_by_name.get(cstr(name_o))
        if slot is None:
            continue
        for v in range(var_count):
            vname_o, start, vsize, vflags = struct.unpack_from("<4I", chunk, var_off + v * var_size)
            vname = cstr(vname_o)
            for byte in range(start, start + vsize, 4):
                reg, comp = divmod(byte, 16)
                cbvars[(slot, reg, comp // 4)] = (vname, (byte - start) // 4)
    return bindings, cbvars


# ---------------------------------------------------------------- uniforms
def read_uniforms(path: Path):
    """Pixel2DTexture[i] TextureParameter(Name, ...) -> {i: Name}; PixelVector/Scalar lists."""
    tex, vec, scal = {}, [], []
    if not path.exists():
        return tex, vec, scal
    for line in path.read_text().splitlines():
        m = re.match(r"(\w+)\[(\d+)\] (.*)", line)
        if not m:
            continue
        kind, idx, expr = m.group(1), int(m.group(2)), m.group(3)
        pm = re.match(r"\w*?Parameter\(([^,)]+)", expr)
        label = pm.group(1) if pm else expr
        if kind == "Pixel2DTexture":
            tex[idx] = label
        elif kind == "PixelVector":
            vec.append(label)
        elif kind == "PixelScalar":
            scal.append(label)
    return tex, vec, scal


def label_for_cb(cbvars, slot, reg, comp_letters, vec_names, scal_names):
    labels = []
    for c in dict.fromkeys(comp_letters):          # unique, in order
        if c not in "xyzw":
            continue
        e = cbvars.get((slot, reg, "xyzw".index(c)))
        if not e:
            continue
        name, elem = e
        # UE3 material uniforms: UniformPixelVector_N (float4 = one vector parameter),
        # UniformPixelScalar_N (float4 = four scalar parameters).
        m = re.match(r"UniformPixelVector_(\d+)$", name)
        if m:
            i = int(m.group(1))
            lab = f"V:{vec_names[i] if i < len(vec_names) else name}"
        else:
            m = re.match(r"UniformPixelScalar(s?)_(\d+)$", name)
            if m:
                i = int(m.group(2)) * 4 + elem if m.group(1) else int(m.group(2))   # LE3 packs 4 per float4, LE2 one each
                lab = f"S:{scal_names[i] if i < len(scal_names) else name}"
            else:
                lab = name if elem == 0 else f"{name}.{'xyzw'[elem % 4]}"
        if lab not in labels:
            labels.append(lab)
    return "|".join(labels) or None


SAMPLE_RE = re.compile(r"^\s*(sample\w*)(?:\([^)]*\))?\s+(r\d+)\.(\w+),\s*([^,]+),\s*(t\d+)\.(\w+)")


def analyze_asm(asm: str, bindings, cbvars, tex_names, vec_names, scal_names):
    """Return (labeled asm, {param: set(channels)})."""
    def tex_label(slot):
        res = bindings.get(("t", slot), f"t{slot}")
        m = re.match(r"Texture2D_(\d+)$", res)
        if m and int(m.group(1)) in tex_names:
            return tex_names[int(m.group(1))]
        return res

    channels = {}
    out = []
    for line in asm.splitlines():
        sm = SAMPLE_RE.match(line)
        if sm:
            dst_mask, src_swz, treg = sm.group(3), sm.group(6), sm.group(5)
            name = tex_label(int(treg[1:]))
            # destination component i receives source channel src_swz[i]
            used = {("rgba"["xyzw".index(src_swz[i])]) for i in range(len(dst_mask)) if i < len(src_swz)}
            # dst mask letters map to swizzle positions by component index
            used = set()
            for d in dst_mask:
                pos = "xyzw".index(d)
                if pos < len(src_swz):
                    used.add("rgba"["xyzw".index(src_swz[pos])])
            channels.setdefault(name, set()).update(used)

        def cb_sub(m):
            slot, reg, swz = int(m.group(1)), int(m.group(2)), m.group(3) or ""
            lab = label_for_cb(cbvars, slot, reg, swz.lstrip(".") or "xyzw", vec_names, scal_names)
            return f"{m.group(0)}<{lab}>" if lab else m.group(0)

        line2 = re.sub(r"\bcb(\d+)\[(\d+)\](\.\w+)?", cb_sub, line)
        line2 = re.sub(r"\bt(\d+)\b", lambda m: f"t{m.group(1)}<{tex_label(int(m.group(1)))}>", line2)
        out.append(line2)
    return "\n".join(out), channels


def main():
    root = Path(sys.argv[1])
    shaders = root / "shaders"
    labeled = root / "labeled"
    labeled.mkdir(exist_ok=True)
    masters = json.loads((root / "masters.json").read_text())
    summary = {}
    for m in masters:
        stem = m.get("shaderStem")
        if not stem:
            continue
        tex_names, vec_names, scal_names = read_uniforms(shaders / f"{stem}.uniforms.txt")
        per_shader = {}
        for asm_name in m.get("shaders", []):
            asm_path = shaders / asm_name
            dxbc_path = asm_path.with_suffix(".dxbc")
            if not asm_path.exists() or not dxbc_path.exists():
                continue
            bindings, cbvars = rdef(dxbc_path.read_bytes())
            text, ch = analyze_asm(asm_path.read_text(errors="replace"), bindings, cbvars, tex_names, vec_names, scal_names)
            (labeled / asm_name).write_text(text)
            shader_type = asm_name[len(stem) + 1:-4]
            per_shader[shader_type] = {k: "".join(c for c in "rgba" if c in v) for k, v in sorted(ch.items())}
        summary[m["master"]] = {
            "uses": len(m.get("usedBy", [])),
            "textureParams": m.get("textureParams", []),
            "scalarParams": m.get("scalarParams", []),
            "vectorParams": m.get("vectorParams", []),
            "channelsRead": per_shader,
            "examples": m.get("usedBy", [])[:6],
            "shaderError": m.get("shaderError"),
        }
    (root / "channels.json").write_text(json.dumps(summary, indent=2))

    lines = [f"# Shader survey — {root.name}", "",
             "Channels each shader reads from each texture parameter (light = per-light pass, base = ambient/emissive pass).", ""]
    for name, s in sorted(summary.items(), key=lambda kv: -kv[1]["uses"]):
        lines.append(f"## {name}  ({s['uses']} slots)")
        if s["shaderError"]:
            lines.append(f"- shader error: {s['shaderError']}")
        light = s["channelsRead"].get("TLightPixelShaderFDirectionalLightPolicyFNoStaticShadowingPolicy", {})
        base = s["channelsRead"].get("TBasePassPixelShaderFNoLightMapPolicySkyLight", {})
        for p in s["textureParams"]:
            lines.append(f"- `{p}`: light={light.get(p, '-')}, base={base.get(p, '-')}")
        if s["scalarParams"]:
            lines.append(f"- scalars: {', '.join(s['scalarParams'])}")
        if s["vectorParams"]:
            lines.append(f"- vectors: {', '.join(s['vectorParams'])}")
        lines.append(f"- e.g. {', '.join(e.split('|')[0].split('/')[-1] + ':' + e.split('|')[1] for e in s['examples'][:4])}")
        lines.append("")
    (root / "REFERENCE.md").write_text("\n".join(lines))
    print(f"{len(summary)} masters analysed -> {root/'REFERENCE.md'}")


if __name__ == "__main__" and len(sys.argv) == 2:
    main()


# ---------------------------------------------------------------- roles + companion tables
LIGHT = "TLightPixelShaderFDirectionalLightPolicyFNoStaticShadowingPolicy"
BASE = "TBasePassPixelShaderFNoLightMapPolicySkyLight"


def master_roles(labeled_dir: Path, stem: str):
    """{param: {channel: role}} combining the per-light pass and the base (ambient/emissive) pass."""
    import roles as R
    res = {}
    light_p = labeled_dir / f"{stem}.{LIGHT}.asm"
    base_p = labeled_dir / f"{stem}.{BASE}.asm"
    if not base_p.exists():
        base_p = labeled_dir / f"{stem}.TBasePassPixelShaderFNoLightMapPolicyNoSkyLight.asm"
    light = R.trace(light_p.read_text()) if light_p.exists() else {}
    base = R.trace(base_p.read_text()) if base_p.exists() else {}
    for p in set(light) | set(base):
        for ch in set(light.get(p, {})) | set(base.get(p, {})):
            lr = set(light.get(p, {}).get(ch, []))
            br = set(base.get(p, {}).get(ch, []))
            roles = set()
            for r in lr | br:
                if r.startswith("xV:") or r.startswith("xS:"):
                    continue
                roles.add(r)
            if "normal" in roles:
                roles = {"normal"} | ({"uv-offset"} & roles)
            if "direct(emissive/unlit)" in roles:
                roles.discard("direct(emissive/unlit)")
                if "direct(emissive/unlit)" in br and not (br - {"direct(emissive/unlit)", "diffuse"}) and not lr:
                    roles.add("emissive")
                elif not roles:
                    roles.add("emissive" if br else "unclassified")
            if "unused-in-output" in roles and len(roles) > 1:
                roles.discard("unused-in-output")
            if {"spec", "gloss"} <= roles:
                roles.discard("spec")      # power channel also scales the pow result
            res.setdefault(p, {})[ch] = "+".join(sorted(roles))
    return res


def companion_tables(root: Path):
    survey = json.loads((root / "survey.json").read_text())
    masters = {m["master"]: m for m in json.loads((root / "masters.json").read_text())}
    pf = root / "probed.json"
    probed = json.loads(pf.read_text())["roles"] if pf.exists() else {}
    cache = {}
    rows = []
    for pkg in survey["packages"]:
        name = pkg["package"].split("/")[-1].removesuffix(".pcc")
        for mesh in pkg.get("meshes", []):
            for slot in mesh.get("slots", []):
                mname = slot.get("master")
                if not mname or mname not in masters or not masters[mname].get("shaderStem"):
                    continue
                stem = masters[mname]["shaderStem"]
                if stem not in cache:
                    cache[stem] = probed.get(mname) or master_roles(root / "labeled", stem)
                r = cache[stem]
                texs = []
                for param, tex in slot.get("textures", {}).items():
                    chans = r.get(param, {})
                    if not chans:
                        continue
                    texs.append({"param": param, "texture": tex,
                                 "channels": {c: chans[c] for c in "rgba" if c in chans}})
                rows.append({"package": name, "mesh": mesh["mesh"].split(".")[-1], "slot": slot["index"],
                             "master": mname.split(".")[-1], "textures": texs})
    NAMES = {"Vixen": "Miranda", "Leading": "Jacob", "Professor": "Mordin", "Convict": "Jack",
             "Mystic": "Samara/Morinth", "Assassin": "Thane", "Geth": "Legion", "Thief": "Kasumi",
             "Veteran": "Zaeed", "Marine": "James", "Prothean": "Javik"}

    def who(pkg):
        m = re.match(r"BioH_(?:END_|Exp3_)?([A-Za-z]+)", pkg)
        if m:
            return NAMES.get(m.group(1), m.group(1))
        if re.match(r"BIOG_HM[MF]_|BIOG_(Male|Female)_Player", pkg):
            return "Shepard / shared human gear"
        return "Other"

    for row in rows:
        row["character"] = who(row["package"])
    rows.sort(key=lambda r: (r["character"] == "Other", r["character"], r["package"], r["mesh"], r["slot"]))
    (root / "slots.json").write_text(json.dumps(rows, indent=1))
    lines = [f"# Texture channel roles per character — {root.name}", "",
             "Derived from the game's compiled shaders (per-light + ambient pass). "
             "Roles: diffuse, spec (highlight strength/colour), gloss (highlight tightness), "
             "scatter/wrap (soft light wrap), reflection-mask (cubemap), emissive, normal, opacity.", ""]
    seen = set()
    current = None
    for row in rows:
        key = (row["package"], row["mesh"], row["slot"])
        if key in seen or not row["textures"]:
            continue
        seen.add(key)
        if row["character"] != current:
            current = row["character"]
            lines.append(f"## {current}")
            lines.append("")
        lines.append(f"### {row['package']} · {row['mesh']} · slot {row['slot']} → `{row['master']}`")
        for t in row["textures"]:
            ch = ", ".join(f"{c.upper()}={v}" for c, v in t["channels"].items())
            lines.append(f"- `{t['texture'].split('.')[-1]}` ({t['param']}): {ch}")
        lines.append("")
    (root / "CHARACTERS.md").write_text("\n".join(lines))
    print(f"{len(rows)} slots -> {root/'CHARACTERS.md'}")


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "--roles":
    companion_tables(Path(sys.argv[1]))


def guide(root: Path):
    """GUIDE.md: per character, each texture once, with what every channel does."""
    rows = json.loads((root / "slots.json").read_text())
    by_char = {}
    for row in rows:
        for t in row["textures"]:
            tex = t["texture"].split(".")[-1]
            if re.search(r"Lash|EYE_|Eye_|GBL_Noise|Cube|Wrinkle|Talk", tex):
                continue
            entry = by_char.setdefault(row["character"], {}).setdefault(tex, {"masters": set(), "channels": {}, "param": t["param"]})
            entry["masters"].add(row["master"])
            for c, v in t["channels"].items():
                entry["channels"].setdefault(c, set()).add(v)
    words = {"diffuse": "colour", "spec": "highlight strength", "gloss": "gloss (highlight tightness)",
             "reflection": "reflection (cubemap) mask", "wrap/scatter": "soft wrap/scatter mask",
             "emissive": "glow", "opacity": "opacity", "normal": "normal", "unused": "not used",
             "diffuse(ambient)": "colour (ambient only)", "diffuse-gray(tinted)": "greyscale base, tinted by material colours"}

    def say(v):
        parts = []
        for r in sorted(v):
            bits = [words.get(b, b.replace("tint-mask", "tint region")) for b in r.split("+")]
            parts.append(" + ".join(bits))
        return " / ".join(parts)

    lines = [f"# Texture guide — {root.name}", "",
             "What each channel of each texture does in-game, measured by running the game's own shaders.",
             "Where one texture is used by several materials, all uses are listed (separated by /).",
             "Armour, clothing and helmet masters are reliable. Heads, hair and eyes mix tint systems and",
             "alpha-tested cards, so treat their rows as hints.", ""]
    for ch_name in sorted(by_char, key=lambda c: (c == "Other", c)):
        if ch_name == "Other":
            continue
        lines.append(f"## {ch_name}")
        lines.append("")
        lines.append("| Texture | R | G | B | A |")
        lines.append("|---|---|---|---|---|")
        for tex, e in sorted(by_char[ch_name].items()):
            cells = [say(e["channels"][c]) if c in e["channels"] else "—" for c in "rgba"]
            if all(c in ("normal", "—") for c in cells):
                cells = ["normal map" if c == "normal" else c for c in cells]
            lines.append(f"| `{tex}` | " + " | ".join(cells) + " |")
        lines.append("")
    (root / "GUIDE.md").write_text("\n".join(lines))
    print(f"guide -> {root / 'GUIDE.md'}")


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "--guide":
    guide(Path(sys.argv[1]))
