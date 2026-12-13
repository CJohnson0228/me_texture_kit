#!/usr/bin/env python3
"""Vectorised interpreter for ps_5_0 disassembly (wine D3DDisassemble output, labeled by analyze.py).

Runs one shader over N lanes at once (numpy). Every register is a float32 array of shape (N, 4); integer and
boolean ops reinterpret the bits (comparisons yield 0xFFFFFFFF), so the usual HLSL bit tricks behave exactly.
Branches (if_nz/if_z/else/endif) run both sides under a lane mask.

Inputs are supplied by callbacks:
  inputs[semantic] -> (N,4)            e.g. "TEXCOORD4" (tangent-space light vector)
  cb(name, slot, reg) -> (4,)          constant-buffer register, label from analyze.py
  tex(name, channel_swizzle_src, coords, kind) -> (N,4)   texture sample result (before swizzle)
"""
import re
import struct
import numpy as np

COMP = "xyzw"


def isgn(dxbc: bytes):
    """{register index: 'TEXCOORD4'} from the input signature chunk."""
    n = struct.unpack_from("<I", dxbc, 28)[0]
    offs = struct.unpack_from(f"<{n}I", dxbc, 32)
    for o in offs:
        if dxbc[o:o + 4] in (b"ISGN", b"ISG1"):
            c = dxbc[o + 8:o + 8 + struct.unpack_from("<I", dxbc, o + 4)[0]]
            cnt = struct.unpack_from("<I", c, 0)[0]
            out = {}
            for i in range(cnt):
                no, si, _sv, _ct, reg, _mask = struct.unpack_from("<IIIIIB", c, 8 + i * 24)
                out[reg] = c[no:c.index(b"\0", no)].decode() + str(si)
            return out
    return {}


def _split(s):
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


_OPND = re.compile(r"^(-)?(\|)?(r\d+|v\d+|o\d+|cb\d+\[\d+\]|t\d+|s\d+|l\([^)]*\)|vCoverage|vPrim)(?:<([^>]*)>)?(?:\.(\w+))?\|?$")


class _M:
    def __init__(self, g):
        self._g = g

    def groups(self):
        return self._g

    def group(self, i):
        return self._g[i - 1]


class OPND:
    """Operand: [-][|]reg[<label>][.swz][|]  — the label may also follow the swizzle."""
    @staticmethod
    def match(text):
        lab = None
        mm = re.search(r"<([^>]*)>", text)
        if mm:
            lab = mm.group(1)
            text = text[:mm.start()] + text[mm.end():]
        m = _OPND.match(text)
        if not m:
            return None
        g = list(m.groups())
        g[3] = lab
        return _M(tuple(g))


class Unsupported(Exception):
    pass


def _lit(text):
    vals = []
    for p in text[2:-1].split(","):
        p = p.strip()
        if p.lower().startswith("0x") or p.lower().startswith("-0x"):
            u = int(p, 16) & 0xFFFFFFFF
            vals.append(np.frombuffer(struct.pack("<I", u), dtype=np.float32)[0])
        elif re.fullmatch(r"-?\d+", p):
            vals.append(np.frombuffer(struct.pack("<i", int(p)), dtype=np.float32)[0])
        else:
            vals.append(np.float32(float(p)))
    while len(vals) < 4:
        vals.append(vals[-1])
    return np.array(vals, dtype=np.float32)


def parse(text):
    prog = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("dcl_", "ps_", "vs_", "//")):
            if line.startswith("dcl_resource_texturecube"):
                prog.append(("@cube", line))
            continue
        m = re.match(r"([a-z_0-9]+)(\([^)]*\))*(?:\s+(.*))?$", line)
        if not m:
            raise Unsupported(line)
        op = m.group(1)
        args = _split(m.group(3) or "")
        prog.append((op, args, line))
    return prog


class Sim:
    def __init__(self, text, sig, n, inputs, cb, tex):
        self.prog = parse(text)
        self.sig = sig
        self.n = n
        self.inputs = inputs
        self.cb = cb
        self.tex = tex
        self.r = {}
        self.o = {}
        self.discard = np.zeros(n, bool)
        self.cube_slots = set()
        for item in self.prog:
            if item[0] == "@cube":
                mm = re.search(r"\bt(\d+)", item[1])
                if mm:
                    self.cube_slots.add(int(mm.group(1)))

    # -------------------------------------------------------------- operands
    def read(self, a):
        m = OPND.match(a.replace(" ", ""))
        if not m:
            raise Unsupported(f"operand {a}")
        neg, ab, reg, label, swz = m.groups()
        if reg.startswith("l("):
            v = np.broadcast_to(_lit(reg), (self.n, 4)).copy()
        elif reg.startswith("r"):
            v = self.r.setdefault(reg, np.zeros((self.n, 4), np.float32))
        elif reg.startswith("o"):
            v = self.o.setdefault(reg, np.zeros((self.n, 4), np.float32))
        elif reg.startswith("v"):
            sem = self.sig.get(int(reg[1:]), reg)
            v = self.inputs(sem)
        elif reg.startswith("cb"):
            slot, idx = re.match(r"cb(\d+)\[(\d+)\]", reg).groups()
            v = np.broadcast_to(np.asarray(self.cb(label or "", int(slot), int(idx)), np.float32), (self.n, 4))
        else:
            raise Unsupported(f"operand {a}")
        if swz:
            swz = (swz + swz[-1] * 4)[:4]
            v = v[:, [COMP.index(c) for c in swz]]
        v = np.array(v, np.float32)
        if ab:
            v = np.abs(v)
        if neg:
            v = -v
        return v

    def write(self, dst, val, sat, mask_lanes):
        m = OPND.match(dst.replace(" ", ""))
        reg, wm = m.group(3), m.group(5) or "xyzw"
        bank = self.r if reg.startswith("r") else self.o
        cur = bank.setdefault(reg, np.zeros((self.n, 4), np.float32))
        if sat:
            val = np.clip(np.nan_to_num(val, nan=0.0), 0, 1)
        for c in wm:
            i = COMP.index(c)
            cur[:, i] = np.where(mask_lanes, val[:, i], cur[:, i])

    @staticmethod
    def u(x):
        return x.view(np.uint32)

    @staticmethod
    def f(u):
        return u.astype(np.uint32).view(np.float32)

    # -------------------------------------------------------------- run
    def run(self):
        TRUE = np.uint32(0xFFFFFFFF)
        stack = []
        active = np.ones(self.n, bool)
        with np.errstate(all="ignore"):
            for item in self.prog:
                if item[0] == "@cube":
                    continue
                op, args, line = item
                base = op.replace("_sat", "")
                sat = op.endswith("_sat")
                if base in ("if_nz", "if_z"):
                    c = self.u(self.read(args[0]))[:, 0] != 0
                    if base == "if_z":
                        c = ~c
                    stack.append((active, c))
                    active = active & c
                    continue
                if base == "else":
                    parent, c = stack[-1]
                    active = parent & ~c
                    continue
                if base == "endif":
                    active, _ = stack.pop()
                    continue
                if base == "ret":
                    break
                if base in ("discard_nz", "discard_z"):
                    c = self.u(self.read(args[0]))[:, 0] != 0
                    if base == "discard_z":
                        c = ~c
                    self.discard |= active & c
                    continue
                if base in ("loop", "endloop", "break", "breakc_nz", "breakc_z", "switch", "case", "call"):
                    raise Unsupported(line)
                if base.startswith(("sample", "ld", "gather")):
                    self._sample(base, args, active)
                    continue
                if base in ("deriv_rtx", "deriv_rty", "deriv_rtx_coarse", "deriv_rty_coarse",
                            "deriv_rtx_fine", "deriv_rty_fine"):
                    self.write(args[0], np.zeros((self.n, 4), np.float32), sat, active)
                    continue
                src = [self.read(a) for a in args[1:]]
                dst = args[0]
                if base in ("sincos",):
                    if not dst.startswith("null"):
                        self.write(dst, np.sin(src[1]), sat, active)
                    if not args[1].startswith("null"):
                        self.write(args[1], np.cos(src[1]), sat, active)
                    continue
                v = self._alu(base, src, line)
                self.write(dst, v, sat, active)
        return self.o

    def _alu(self, op, s, line):
        u, f = self.u, self.f
        T = np.uint32(0xFFFFFFFF)
        if op == "mov": return s[0]
        if op == "add": return s[0] + s[1]
        if op == "mul": return s[0] * s[1]
        if op == "mad": return s[0] * s[1] + s[2]
        if op == "div": return s[0] / s[1]
        if op == "min": return np.minimum(s[0], s[1])
        if op == "max": return np.maximum(s[0], s[1])
        if op in ("dp2", "dp3", "dp4"):
            k = int(op[2])
            d = (s[0][:, :k] * s[1][:, :k]).sum(1, keepdims=True)
            return np.repeat(d, 4, 1).astype(np.float32)
        if op == "rsq": return 1 / np.sqrt(s[0])
        if op == "sqrt": return np.sqrt(s[0])
        if op == "rcp": return 1 / s[0]
        if op == "log": return np.log2(s[0])
        if op == "exp": return np.exp2(s[0])
        if op == "frc": return s[0] - np.floor(s[0])
        if op == "round_ni": return np.floor(s[0])
        if op == "round_pi": return np.ceil(s[0])
        if op == "round_z": return np.trunc(s[0])
        if op == "round_ne": return np.round(s[0])
        if op in ("lt", "ge", "eq", "ne"):
            a, b = s
            c = {"lt": a < b, "ge": a >= b, "eq": a == b, "ne": a != b}[op]
            return f(np.where(c, T, np.uint32(0)))
        if op in ("ilt", "ige", "ieq", "ine", "ult", "uge"):
            a, b = u(s[0]).view(np.int32), u(s[1]).view(np.int32)
            if op.startswith("u"):
                a, b = u(s[0]), u(s[1])
            c = {"ilt": a < b, "ige": a >= b, "ieq": a == b, "ine": a != b, "ult": a < b, "uge": a >= b}[op]
            return f(np.where(c, T, np.uint32(0)))
        if op == "and": return f(u(s[0]) & u(s[1]))
        if op == "or": return f(u(s[0]) | u(s[1]))
        if op == "xor": return f(u(s[0]) ^ u(s[1]))
        if op == "not": return f(~u(s[0]))
        if op == "movc": return np.where(u(s[0]) != 0, s[1], s[2])
        if op == "ftoi": return f(np.nan_to_num(s[0]).astype(np.int32).view(np.uint32))
        if op == "ftou": return f(np.clip(np.nan_to_num(s[0]), 0, None).astype(np.uint32))
        if op == "itof": return u(s[0]).view(np.int32).astype(np.float32)
        if op == "utof": return u(s[0]).astype(np.float32)
        if op == "iadd": return f((u(s[0]).view(np.int32) + u(s[1]).view(np.int32)).view(np.uint32))
        if op == "imul": return f((u(s[0]).view(np.int32) * u(s[1]).view(np.int32)).view(np.uint32))
        if op == "ishl": return f(u(s[0]) << (u(s[1]) & 31))
        if op == "ushr": return f(u(s[0]) >> (u(s[1]) & 31))
        if op == "ineg": return f((-u(s[0]).view(np.int32)).view(np.uint32))
        if op == "imax": return f(np.maximum(u(s[0]).view(np.int32), u(s[1]).view(np.int32)).view(np.uint32))
        if op == "imin": return f(np.minimum(u(s[0]).view(np.int32), u(s[1]).view(np.int32)).view(np.uint32))
        if op == "f16tof32" or op == "f32tof16": return s[0]
        raise Unsupported(line)

    def _sample(self, op, args, active):
        dst, coord, res = args[0], args[1], args[2]
        rm = re.match(r"t(\d+)(?:<([^>]*)>)?(?:\.(\w+))?", res.replace(" ", ""))
        slot, name, swz = int(rm.group(1)), rm.group(2) or f"t{rm.group(1)}", rm.group(3) or "xyzw"
        kind = "cube" if slot in self.cube_slots else "2d"
        coords = self.read(coord)
        texel = np.asarray(self.tex(name, kind, coords), np.float32)          # (N,4) rgba
        swz = (swz + swz[-1] * 4)[:4]
        val = texel[:, [COMP.index(c) for c in swz]]
        self.write(dst, val, False, active)
