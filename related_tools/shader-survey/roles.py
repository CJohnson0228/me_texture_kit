#!/usr/bin/env python3
"""Classify what each texture channel does in a labeled UE3/LE pixel shader (output of analyze.py).

Taint tracing: every sampled texture channel becomes a taint element (param, channel, tags). Elements
flow through registers per component. At multiplies, elements pick up the *flags* of the other operand
(log / pow / N.L / cubemap / named constants), which is how a channel's role is recognised:

  multiplied by log(x) then exp      -> gloss (specular power)
  multiplied by pow(...)             -> specular strength
  multiplied by N.L or sky/ambient   -> diffuse
  multiplied by WrapLightingParameters -> scattering / wrap mask
  multiplied by a cubemap sample     -> reflection mask
  reaches the output with none        -> emissive (base pass) / unclassified
  feeds texture coordinates / normal  -> normal

usage: roles.py <labeled .asm> [...]       prints {param: {channel: [roles]}}
       import roles; roles.trace(text)
"""
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from collections import defaultdict

COMP = "xyzw"
CH = "rgba"

import dxsim  # noqa: E402
OPERAND_RE = dxsim.OPND     # same groups: neg, abs, reg, label, swizzle (label may follow the swizzle)
LIT_RE = re.compile(r"-?l\(([^)]*)\)")


def split_operands(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "(<[":
            depth += 1
        elif ch in ")>]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


class Val:
    """Per-component taint: list of 4 sets of elements. Element = (kind, name, tags frozenset)."""
    __slots__ = ("c",)

    def __init__(self, c=None):
        self.c = c or [set(), set(), set(), set()]


def flags_of(s):
    return {e[1] for e in s if e[0] == "#"} | {"@" + e[1] for e in s if e[0] == "@"}


def tag(elements, flags):
    if not flags:
        return set(elements)
    out = set()
    for k, n, t in elements:
        if k == "T":
            out.add((k, n, t | frozenset(flags)))
        else:
            out.add((k, n, t))
    return out


def trace(text):
    regs = defaultdict(Val)
    tex_types = {}
    roles = defaultdict(set)          # (param, ch) -> roles
    used = set()

    def read(op, comps_needed):
        """Return list (len 4) of taint sets for operand op, swizzled."""
        m = OPERAND_RE.match(op)
        if not m:
            return [set()] * 4
        reg, label, swz = m.group(3), m.group(4), m.group(5) or "xyzw"
        swz = (swz + swz[-1] * 4)[:4]
        if reg.startswith("cb"):
            s = set()
            if label:
                for part in label.split("|"):
                    s.add(("@", part.split(".")[0], frozenset()))
            return [set(s) for _ in range(4)]
        if reg.startswith(("r", "v", "o")):
            v = regs[reg]
            return [set(v.c[COMP.index(ch)]) for ch in swz]
        return [set()] * 4

    def write(dst, comps):
        m = OPERAND_RE.match(dst)
        reg, mask = m.group(3), m.group(5) or "xyzw"
        v = regs[reg]
        for i, ch in enumerate(COMP):
            if ch in mask:
                v.c[i] = comps[i]
        return reg, mask

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("dcl_", "ps_", "vs_", "//", "if_", "else", "endif", "ret", "loop", "endloop", "break")):
            if line.startswith("dcl_resource_texturecube"):
                m = re.search(r"\bt(\d+)", line)
                if m:
                    tex_types[int(m.group(1))] = "cube"
            if line.startswith("discard") or line.startswith("if_"):
                pass
            continue
        mm = re.match(r"(\w+)(?:\([^)]*\))*\s+(.*)", line)
        if not mm:
            continue
        op, rest = mm.group(1), mm.group(2)
        ops = split_operands(rest)
        if not ops:
            continue
        base = op.replace("_sat", "")

        if base.startswith("sample") or base.startswith("ld"):
            # sample dst, coord, tN<Name>.swz, sN
            dst, coord, res = ops[0], ops[1], ops[2]
            rm = re.match(r"t(\d+)(?:<([^>]*)>)?(?:\.(\w+))?", res)
            name = rm.group(2) or f"t{rm.group(1)}"
            swz = rm.group(3) or "xyzw"
            dmask = (OPERAND_RE.match(dst).group(5)) or "xyzw"
            coord_t = read(coord, 4)
            coord_elems = set().union(*coord_t)
            is_cube = "cube" in line or tex_types.get(int(rm.group(1))) == "cube" or "Cube" in name
            out = [set(), set(), set(), set()]
            for i, d in enumerate(COMP):
                if d in dmask:
                    src_ch = CH[COMP.index(swz[i])]
                    if is_cube:
                        out[i] = {("#", "cube", frozenset())}
                    elif name in ("LightAttenuationTexture",) or name.startswith("t"):
                        out[i] = {("#", "shadow", frozenset())}
                    else:
                        out[i] = {("T", f"{name}.{src_ch}", frozenset())}
                        used.add((name, src_ch))
            # textures that feed coordinates of another lookup (normal for cubemap, UV offsets)
            for k, n, t in coord_elems:
                if k == "T":
                    roles[n].add("normal" if is_cube else "uv-offset")
            write(dst, out)
            continue

        if base in ("discard_nz", "discard_z", "discard"):
            for s in read(ops[0], 4):
                for k, n, t in s:
                    if k == "T":
                        roles[n].add("opacity-mask(clip)")
            continue

        dst = ops[0]
        srcs = ops[1:]
        dm = OPERAND_RE.match(dst)
        if not dm:
            continue
        dmask = dm.group(5) or "xyzw"
        S = [read(s, 4) for s in srcs]
        unpack = (base == "mad" and len(srcs) == 3
                  and re.search(r"l\(2\.0+e\+00", srcs[1]) is not None
                  and re.search(r"-?l\(-1\.0+e\+00", srcs[2]) is not None)
        out = [set(), set(), set(), set()]

        if base in ("dp2", "dp3", "dp4"):
            n = int(base[2])
            a = set().union(*S[0][:n])
            b = set().union(*S[1][:n])
            res = tag(a, flags_of(b)) | tag(b, flags_of(a))
            nrm_in = {e for e in a | b if e[0] == "T" and "nrm" in e[2]}
            # a dot product involving an unpacked normal: N.L / N.V / R.L
            if nrm_in:
                res = {e for e in res if not (e[0] == "T" and "nrm" in e[2])}
                res.add(("#", "ndotl", frozenset()))
                for k, nme, t in nrm_in:
                    roles[nme].add("normal")
            for i, d in enumerate(COMP):
                if d in dmask:
                    out[i] = set(res)
        else:
            for i, d in enumerate(COMP):
                if d not in dmask:
                    continue
                comps = [s[i] for s in S]
                if base == "mul":
                    a, b = comps
                    out[i] = tag(a, flags_of(b)) | tag(b, flags_of(a))
                elif base == "mad":
                    a, b, c = comps
                    if unpack:          # x*2-1: normal-map unpack, not a lighting multiply
                        out[i] = tag(a, {"nrm"}) | set(c)
                    else:
                        out[i] = tag(a, flags_of(b)) | tag(b, flags_of(a)) | set(c)
                elif base == "div":
                    a, b = comps
                    out[i] = set(a) | tag(b, {"divisor"})
                elif base == "log":
                    out[i] = set(comps[0]) | {("#", "log", frozenset())}
                elif base == "exp":
                    src = comps[0]
                    if "log" in flags_of(src):
                        res = set()
                        for k, n, t in src:
                            if k == "T":
                                res.add((k, n, t | {"exp"}))
                        res.add(("#", "pow", frozenset()))
                        out[i] = res
                    else:
                        out[i] = set(src)
                else:
                    out[i] = set().union(*comps) if comps else set()
        write(dst, out)

    # Roles from accumulated tags of elements that reach outputs (and of all live elements).
    finals = set()
    for reg, v in regs.items():
        if reg.startswith("o"):
            for i, s in enumerate(v.c):
                for e in s:
                    finals.add((reg, i, e))
    reached = set()
    for reg, i, (k, n, t) in finals:
        if k != "T":
            continue
        reached.add(n)
        if reg == "o0" and i == 3:
            roles[n].add("output-alpha")
            continue
        if reg != "o0":
            continue
        if "log" in t and "exp" in t and "pow" not in t:
            roles[n].add("gloss")
        elif "pow" in t:
            roles[n].add("spec")
        elif "cube" in t:
            roles[n].add("reflection-mask")
        elif "@WrapLightingParameters" in t:
            roles[n].add("scatter/wrap")
        elif "ndotl" in t or any(x.startswith(("@UpperSkyColor", "@LowerSkyColor", "@AmbientColorAndSkyFactor")) for x in t):
            roles[n].add("diffuse")
        elif "divisor" in t:
            roles[n].add("scatter/wrap")
        else:
            roles[n].add("direct(emissive/unlit)")
        for x in t:
            if x.startswith("@V:") or x.startswith("@S:"):
                roles[n].add("x" + x[1:])
    for name, ch in used:
        if f"{name}.{ch}" not in reached and not roles.get(f"{name}.{ch}"):
            roles[f"{name}.{ch}"].add("unused-in-output")
    out = defaultdict(dict)
    for key, r in roles.items():
        name, ch = key.rsplit(".", 1)
        out[name][ch] = sorted(r)
    return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}


if __name__ == "__main__":
    import json
    for p in sys.argv[1:]:
        print("==", p.rsplit("/", 1)[-1])
        print(json.dumps(trace(open(p).read()), indent=1))
