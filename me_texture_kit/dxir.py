"""Translate the game's compiled pixel shaders (ps_5_0 disassembly) into a scalar expression graph.

The graph (IR) is what shadergen.py turns into Blender shader nodes. Everything is per scalar lane:
each register component is a value that is either a Python float (constant, folded at translate time)
or a Ref to an IR node. Branches on constants are resolved statically; real branches become selects.
Booleans are 1.0/0.0 (the GPU uses all-ones bit masks; and/movc/if only ever test them).

IR ops:   in(name)                        lane input (tangent-space light vector, UV, engine colours...)
          add mul mad div min max         arithmetic
          rsq sqrt log2 exp2 frc floor ceil trunc round abs sat sin cos
          lt eq ne0 not and or            booleans (1/0)
          sel(c, a, b)                    c ? a : b
          tex(name, kind, x, y, z) -> texc(tex, channel)   texture sample (2d or cube)
"""
import math
import re
import struct

COMP = "xyzw"


class Unsupported(Exception):
    pass


# ------------------------------------------------------------------ parsing (as tools/shader-survey/dxsim)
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


_OPND = re.compile(r"^(-)?(\|)?(r\d+|v\d+|o\d+|cb\d+\[\d+\]|t\d+|s\d+|l\([^)]*\)|null)(?:\.(\w+))?\|?$")


def operand(text):
    text = re.sub(r"<[^>]*>", "", text.replace(" ", ""))
    m = _OPND.match(text)
    if not m:
        raise Unsupported(f"operand {text}")
    return m.groups()       # neg, abs, reg, swizzle


def _f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def literal(text):
    vals = []
    for p in text[2:-1].split(","):
        p = p.strip()
        if p.lower().lstrip("-").startswith("0x"):
            vals.append(_f32(int(p, 16)))
        elif re.fullmatch(r"-?\d+", p):
            vals.append(_f32(int(p)))
        else:
            vals.append(float(p))
    while len(vals) < 4:
        vals.append(vals[-1])
    return vals


def parse(text):
    prog, cube_slots = [], set()
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("dcl_resource_texturecube"):
            m = re.search(r"\bt(\d+)", line)
            if m:
                cube_slots.add(int(m.group(1)))
            continue
        if not line or line.startswith(("dcl_", "ps_", "vs_", "//")):
            continue
        m = re.match(r"([a-z_0-9]+)(\([^)]*\))*(?:\s+(.*))?$", line)
        if not m:
            raise Unsupported(line)
        prog.append((m.group(1), _split(m.group(3) or ""), line))
    return prog, cube_slots


# ------------------------------------------------------------------ uniform expressions
def _parse_expr(s):
    """'Name(a, b, K=v)' / '(1,2,3,4)' / number → nested (name, [args], {kw}) / list / float."""
    s = s.strip()
    if s.startswith("("):
        return [float(x) for x in s[1:-1].split(",")]
    m = re.match(r"(\w+)\((.*)\)$", s, re.S)
    if not m:
        try:
            return float(s)
        except ValueError:
            return s
    args, kw = [], {}
    for a in _split(m.group(2)):
        km = re.match(r"(\w+)=(.*)$", a, re.S)
        if km and "(" not in km.group(1):
            kw[km.group(1)] = _parse_expr(km.group(2))
        else:
            args.append(_parse_expr(a))
    return (m.group(1), args, kw)


def _v4(x):
    if isinstance(x, (int, float)):
        return [float(x)] * 4
    x = list(x) + [0.0] * 4
    return [float(v) for v in x[:4]]


def eval_uniform(expr, scalars, vectors, time=0.0):
    """Evaluate a material uniform expression → 4 floats (parameters from the material instance)."""
    def ev(e):
        if isinstance(e, float):
            return [e] * 4
        if isinstance(e, list):
            return _v4(e)
        if isinstance(e, str):
            return [0.0] * 4
        name, args, kw = e
        if name == "VectorParameter":
            pname = args[0] if isinstance(args[0], str) else ""
            val = vectors.get(pname)
            if val:
                return _v4(val)
            return _v4(args[1]) if len(args) > 1 and isinstance(args[1], list) else [0.0, 0.0, 0.0, 1.0]
        if name == "ScalarParameter":
            pname = args[0] if isinstance(args[0], str) else ""
            val = scalars.get(pname, kw.get("DefaultValue", 0.0))
            return [float(val)] * 4
        if name == "Constant":
            return _v4(args[0] if args else 0.0)
        if name == "Time":
            return [time] * 4
        if name == "FoldedMath":
            a, b = ev(args[0]), ev(args[1])
            op = kw.get("Op", "Mul")
            f = {"Mul": lambda x, y: x * y, "Add": lambda x, y: x + y, "Sub": lambda x, y: x - y,
                 "Div": lambda x, y: x / y if y else 0.0}.get(op)
            if op == "Dot":
                d = sum(x * y for x, y in zip(a, b))
                return [d] * 4
            return [f(x, y) for x, y in zip(a, b)] if f else a
        if name == "Periodic":
            return [x - math.floor(x) for x in ev(args[0])]
        if name == "Sine":
            return [math.sin(x) for x in ev(args[0])]
        if name == "Cosine":
            return [math.cos(x) for x in ev(args[0])]
        if name == "Max":
            return [max(x, y) for x, y in zip(ev(args[0]), ev(args[1]))]
        if name == "Min":
            return [min(x, y) for x, y in zip(ev(args[0]), ev(args[1]))]
        if name == "Clamp":
            v, lo, hi = ev(args[0]), ev(args[1]), ev(args[2])
            return [min(max(x, a), b) for x, a, b in zip(v, lo, hi)]
        if name == "AppendVector":
            n = int(kw.get("NumComponentsA", 1))
            return (ev(args[0])[:n] + ev(args[1]))[:4]
        if name in ("Abs",):
            return [abs(x) for x in ev(args[0])]
        return [0.0] * 4
    return ev(_parse_expr(expr))


# ------------------------------------------------------------------ IR
class Ref(int):
    pass


class IR:
    def __init__(self):
        self.nodes = []          # (op, args)
        self._cse = {}
        self.bools = set()

    def _key(self, a):
        return ("r", int(a)) if isinstance(a, Ref) else ("c", float(a)) if isinstance(a, float) else a

    def op(self, name, *args, boolean=False):
        key = (name,) + tuple(self._key(a) for a in args)
        r = self._cse.get(key)
        if r is None:
            r = Ref(len(self.nodes))
            self.nodes.append((name, args))
            self._cse[key] = r
            if boolean:
                self.bools.add(r)
        return r

    def is_bool(self, v):
        return (isinstance(v, Ref) and v in self.bools) or (isinstance(v, float) and v in (0.0, 1.0))

    # ---- folding helpers
    @staticmethod
    def const(v):
        return isinstance(v, float)

    def add(self, a, b):
        if self.const(a) and self.const(b):
            return a + b
        if self.const(a) and a == 0.0:
            return b
        if self.const(b) and b == 0.0:
            return a
        return self.op("add", a, b)

    def mul(self, a, b):
        if self.const(a) and self.const(b):
            return a * b
        for x, y in ((a, b), (b, a)):
            if self.const(x):
                if x == 0.0:
                    return 0.0
                if x == 1.0:
                    return y
        return self.op("mul", a, b)

    def mad(self, a, b, c):
        p = self.mul(a, b)
        return self.add(p, c)

    def neg(self, a):
        return -a if self.const(a) else self.mul(a, -1.0)

    def unary(self, name, a):
        if self.const(a):
            return _fold1(name, a)
        return self.op(name, a, boolean=name in ("not", "ne0"))

    def binary(self, name, a, b):
        if self.const(a) and self.const(b):
            return _fold2(name, a, b)
        return self.op(name, a, b, boolean=name in ("lt", "eq", "and_b", "or_b"))

    def truth(self, v):
        """Any value → boolean (non-zero test, as the GPU's if/movc)."""
        if self.const(v):
            return 1.0 if (v != 0.0 or math.isnan(v)) else 0.0
        return v if self.is_bool(v) else self.unary("ne0", v)

    def sel(self, c, a, b):
        c = self.truth(c)
        if self.const(c):
            return a if c else b
        if a is b or (self.const(a) and self.const(b) and a == b):
            return a
        if self.const(a) and self.const(b) and a == 1.0 and b == 0.0:
            return c
        return self.op("sel", c, a, b)


def _fold1(name, a):
    try:
        if name == "rsq": return 1.0 / math.sqrt(a) if a > 0 else math.inf
        if name == "sqrt": return math.sqrt(a) if a >= 0 else math.nan
        if name == "log2": return math.log2(a) if a > 0 else (-math.inf if a == 0 else math.nan)
        if name == "exp2": return 2.0 ** a
        if name == "frc": return a - math.floor(a)
        if name == "floor": return float(math.floor(a))
        if name == "ceil": return float(math.ceil(a))
        if name == "trunc": return float(math.trunc(a))
        if name == "round": return float(round(a))
        if name == "abs": return abs(a)
        if name == "sat": return min(max(a, 0.0), 1.0) if not math.isnan(a) else 0.0
        if name == "sin": return math.sin(a)
        if name == "cos": return math.cos(a)
        if name == "not": return 0.0 if a else 1.0
        if name == "ne0": return 1.0 if a != 0.0 else 0.0
        if name == "rcp": return 1.0 / a if a else math.inf
    except (OverflowError, ValueError):
        return math.inf
    raise Unsupported(name)


def _fold2(name, a, b):
    if name == "div": return a / b if b else (math.inf if a > 0 else -math.inf if a < 0 else math.nan)
    if name == "min": return min(a, b)
    if name == "max": return max(a, b)
    if name == "lt": return 1.0 if a < b else 0.0
    if name == "eq": return 1.0 if a == b else 0.0
    if name == "and_b": return 1.0 if (a and b) else 0.0
    if name == "or_b": return 1.0 if (a or b) else 0.0
    raise Unsupported(name)


# ------------------------------------------------------------------ translator
class Translator:
    """Runs one pass's disassembly symbolically.

    inputs(semantic, lane) -> value       (Ref from ir.op('in', ...) or float)
    cb(slot, reg, comp)    -> value
    """

    def __init__(self, ir, text, sig, inputs, cb):
        self.ir = ir
        self.prog, self.cube_slots = parse(text)
        self.sig = {int(k): v for k, v in sig.items()}
        self.inputs = inputs
        self.cb = cb
        self.regs = {}
        self.discard = 0.0

    def read(self, text):
        neg, ab, reg, swz = operand(text)
        if reg.startswith("l("):
            lanes = literal(reg)
        elif reg[0] in "ro":
            lanes = self.regs.get(reg, [0.0] * 4)
        elif reg[0] == "v":
            sem = self.sig.get(int(reg[1:]), reg)
            lanes = [self.inputs(sem, i) for i in range(4)]
        elif reg.startswith("cb"):
            slot, idx = map(int, re.match(r"cb(\d+)\[(\d+)\]", reg).groups())
            lanes = [self.cb(slot, idx, i) for i in range(4)]
        else:
            raise Unsupported(text)
        if swz:
            swz = (swz + swz[-1] * 4)[:4]
            lanes = [lanes[COMP.index(c)] for c in swz]
        lanes = list(lanes)
        if ab:
            lanes = [self.ir.unary("abs", v) for v in lanes]
        if neg:
            lanes = [self.ir.neg(v) for v in lanes]
        return lanes

    def write(self, dst, lanes, sat=False):
        neg, ab, reg, wm = operand(dst)
        if reg == "null":
            return
        cur = list(self.regs.get(reg, [0.0] * 4))
        for c in (wm or "xyzw"):
            i = COMP.index(c)
            v = lanes[i]
            cur[i] = self.ir.unary("sat", v) if sat else v
        self.regs[reg] = cur

    def run(self):
        ir = self.ir
        stack = []
        for op, args, line in self.prog:
            base = op.replace("_sat", "")
            sat = op.endswith("_sat")
            if base in ("if_nz", "if_z"):
                c = ir.truth(self.read(args[0])[0])
                if base == "if_z":
                    c = ir.unary("not", c) if not ir.const(c) else (0.0 if c else 1.0)
                stack.append({"c": c, "before": dict(self.regs), "disc": self.discard, "then": None})
                continue
            if base == "else":
                fr = stack[-1]
                fr["then"] = (dict(self.regs), self.discard)
                self.regs = dict(fr["before"])
                self.discard = fr["disc"]
                continue
            if base == "endif":
                fr = stack.pop()
                if fr["then"] is None:
                    then_regs, then_disc = dict(self.regs), self.discard
                    else_regs, else_disc = fr["before"], fr["disc"]
                else:
                    then_regs, then_disc = fr["then"]
                    else_regs, else_disc = dict(self.regs), self.discard
                c = fr["c"]
                merged = {}
                for reg in set(then_regs) | set(else_regs):
                    t = then_regs.get(reg, [0.0] * 4)
                    e = else_regs.get(reg, [0.0] * 4)
                    merged[reg] = [tv if tv is ev else ir.sel(c, tv, ev) for tv, ev in zip(t, e)]
                self.regs = merged
                self.discard = then_disc if then_disc is else_disc else ir.sel(c, then_disc, else_disc)
                continue
            if base == "ret":
                if stack:
                    raise Unsupported("ret inside branch")
                break
            if base in ("discard_nz", "discard_z"):
                c = ir.truth(self.read(args[0])[0])
                if base == "discard_z":
                    c = ir.unary("not", c) if not ir.const(c) else (0.0 if c else 1.0)
                prev = self.discard
                self.discard = c if (ir.const(prev) and prev == 0.0) else ir.binary("or_b", ir.truth(prev), c)
                continue
            if base.startswith("sample") or base.startswith("ld") or base.startswith("gather"):
                self._sample(base, args)
                continue
            if base.startswith("deriv"):
                self.write(args[0], [0.0] * 4, sat)
                continue
            if base == "sincos":
                src = self.read(args[2])
                if not args[0].startswith("null"):
                    self.write(args[0], [ir.unary("sin", v) for v in src], sat)
                if not args[1].startswith("null"):
                    self.write(args[1], [ir.unary("cos", v) for v in src], sat)
                continue
            if base in ("loop", "endloop", "break", "breakc_nz", "breakc_z", "switch", "case", "call"):
                raise Unsupported(line)
            src = [self.read(a) for a in args[1:]]
            self.write(args[0], self._alu(base, src, line), sat)
        return self.regs

    def _alu(self, op, s, line):
        ir = self.ir
        L = range(4)
        if op == "mov": return s[0]
        if op == "add": return [ir.add(s[0][i], s[1][i]) for i in L]
        if op == "mul": return [ir.mul(s[0][i], s[1][i]) for i in L]
        if op == "mad": return [ir.mad(s[0][i], s[1][i], s[2][i]) for i in L]
        if op in ("div", "min", "max"):
            return [ir.binary(op, s[0][i], s[1][i]) for i in L]
        if op in ("dp2", "dp3", "dp4"):
            k = int(op[2])
            acc = ir.mul(s[0][0], s[1][0])
            for i in range(1, k):
                acc = ir.mad(s[0][i], s[1][i], acc)
            return [acc] * 4
        unary = {"rsq": "rsq", "sqrt": "sqrt", "log": "log2", "exp": "exp2", "frc": "frc", "round_ni": "floor",
                 "round_pi": "ceil", "round_z": "trunc", "round_ne": "round", "rcp": "rcp"}
        if op in unary:
            return [ir.unary(unary[op], v) for v in s[0]]
        if op == "lt": return [ir.binary("lt", s[0][i], s[1][i]) for i in L]
        if op == "ge": return [self._not(ir.binary("lt", s[0][i], s[1][i])) for i in L]
        if op == "eq": return [ir.binary("eq", s[0][i], s[1][i]) for i in L]
        if op == "ne": return [self._not(ir.binary("eq", s[0][i], s[1][i])) for i in L]
        if op == "movc": return [ir.sel(s[0][i], s[1][i], s[2][i]) for i in L]
        if op == "and":
            out = []
            for i in L:
                a, b = s[0][i], s[1][i]
                if ir.is_bool(a) and ir.is_bool(b):
                    out.append(ir.binary("and_b", a, b) if not (ir.const(a) and ir.const(b)) else float(bool(a and b)))
                elif ir.is_bool(a) and not ir.const(a):
                    out.append(ir.sel(a, b, 0.0))          # mask & value
                elif ir.is_bool(b) and not ir.const(b):
                    out.append(ir.sel(b, a, 0.0))
                elif ir.const(a) and ir.const(b):
                    ua = struct.unpack("<I", struct.pack("<f", a))[0]
                    ub = struct.unpack("<I", struct.pack("<f", b))[0]
                    out.append(_f32(ua & ub))
                else:
                    raise Unsupported(line)
            return out
        if op == "or":
            out = []
            for i in L:
                a, b = s[0][i], s[1][i]
                if ir.is_bool(a) and ir.is_bool(b):
                    out.append(ir.binary("or_b", a, b))
                else:
                    raise Unsupported(line)
            return out
        if op == "not":
            if all(ir.is_bool(v) for v in s[0]):
                return [self._not(v) for v in s[0]]
            raise Unsupported(line)
        raise Unsupported(line)

    def _not(self, v):
        return (0.0 if v else 1.0) if self.ir.const(v) else self.ir.unary("not", v)

    def _sample(self, op, args):
        dst, coord, res = args[0], args[1], args[2]
        rm = re.match(r"t(\d+)(?:<([^>]*)>)?(?:\.(\w+))?", res.replace(" ", ""))
        slot, name, swz = int(rm.group(1)), rm.group(2) or f"t{rm.group(1)}", rm.group(3) or "xyzw"
        kind = "cube" if slot in self.cube_slots else "2d"
        c = self.read(coord)
        t = self.ir.op("tex", name, kind, c[0], c[1], c[2] if kind == "cube" else 0.0)
        texel = [self.ir.op("texc", t, i) for i in range(4)]
        swz = (swz + swz[-1] * 4)[:4]
        self.write(dst, [texel[COMP.index(ch)] for ch in swz])


# ------------------------------------------------------------------ numeric evaluation (tests)
def evaluate(ir, roots, inputs, tex):
    """numpy evaluation of IR values. inputs(name)->(N,) ; tex(name, kind, x, y, z)->(N,4)."""
    import numpy as np
    cache = {}

    def val(a):
        if isinstance(a, Ref):
            return node(int(a))
        return a

    def node(i):
        if i in cache:
            return cache[i]
        name, args = ir.nodes[i]
        with np.errstate(all="ignore"):
            if name == "in":
                r = inputs(args[0])
            elif name == "tex":
                r = tex(args[0], args[1], val(args[2]), val(args[3]), val(args[4]))
            elif name == "texc":
                r = val(args[0])[:, args[1]]
            else:
                v = [val(a) for a in args]
                r = {
                    "add": lambda: v[0] + v[1], "mul": lambda: v[0] * v[1],
                    "div": lambda: np.float32(v[0]) / v[1], "min": lambda: np.minimum(v[0], v[1]),
                    "max": lambda: np.maximum(v[0], v[1]), "rsq": lambda: 1 / np.sqrt(v[0]),
                    "sqrt": lambda: np.sqrt(v[0]), "log2": lambda: np.log2(v[0]), "exp2": lambda: np.exp2(v[0]),
                    "frc": lambda: v[0] - np.floor(v[0]), "floor": lambda: np.floor(v[0]),
                    "ceil": lambda: np.ceil(v[0]), "trunc": lambda: np.trunc(v[0]), "round": lambda: np.round(v[0]),
                    "abs": lambda: np.abs(v[0]), "rcp": lambda: 1 / np.float32(v[0]),
                    "sat": lambda: np.clip(np.nan_to_num(v[0], nan=0.0), 0, 1),
                    "sin": lambda: np.sin(v[0]), "cos": lambda: np.cos(v[0]),
                    "lt": lambda: (np.asarray(v[0]) < v[1]).astype(np.float32),
                    "eq": lambda: (np.asarray(v[0]) == v[1]).astype(np.float32),
                    "ne0": lambda: (np.asarray(v[0]) != 0).astype(np.float32),
                    "not": lambda: 1 - np.asarray(v[0], np.float32),
                    "and_b": lambda: np.asarray(v[0]) * v[1], "or_b": lambda: np.maximum(v[0], v[1]),
                    "sel": lambda: np.where(np.asarray(v[0]) != 0, v[1], v[2]),
                }[name]()
        cache[i] = r
        return r

    return [val(r) for r in roots]


def reachable(ir, roots):
    seen, stack = set(), [int(r) for r in roots if isinstance(r, Ref)]
    while stack:
        i = stack.pop()
        if i in seen:
            continue
        seen.add(i)
        for a in ir.nodes[i][1]:
            if isinstance(a, Ref):
                stack.append(int(a))
    return seen


# ------------------------------------------------------------------ binding a master + material instance
ENGINE_CONST = {
    "bReceiveDynamicShadows": 0.0, "bEnableDistanceShadowFading": 0.0, "CharacterMask": 0.0,
    "MotionBlurMask": 0.0, "TwoSidedSign": 1.0, "DynamicScale": 1.0,
}
ENGINE_VEC = {
    "WrapLightingParameters": [1.0, 1.0, 1.0, 1.0], "ScreenPositionScaleBias": [1.0, 1.0, 0.0, 0.0],
    "MinZ_MaxZRatio": [1.0, 1.0, 1.0, 1.0], "LocalToWorldRotDeterminantFlip": [1.0, 1.0, 1.0, 1.0],
}
ENGINE_INPUT = {   # name → (input prefix, constant w)
    "LightColor": ("Key", 0.0), "LightColorAndFalloffExponent": ("Key", 2.0),
    "UpperSkyColor": ("Upper", 0.0), "LowerSkyColor": ("Lower", 0.0), "AmbientColorAndSkyFactor": ("Ambient", 1.0),
}
# semantic → input prefix, per pass. Tangent-space vectors: L (light), V (camera), Sky (world up).
SEMANTICS = {
    "light": {"TEXCOORD0": "uv", "TEXCOORD4": "L", "TEXCOORD6": "V", "TEXCOORD10": "Tw", "TEXCOORD11": "Nw"},
    "base": {"TEXCOORD0": "uv", "TEXCOORD6": "V", "TEXCOORD7": "Sky", "TEXCOORD10": "Tw", "TEXCOORD11": "Nw"},
}
LANES = "xyzw"


class Binding:
    """IR for one material: both passes of its master with the instance's parameter values."""

    def __init__(self, pack, scalars, vectors):
        self.pack = pack
        u = pack["uniforms"]
        self.vec = [eval_uniform(e, scalars, vectors) for e in u["vec"]]
        sc = [eval_uniform(e, scalars, vectors)[0] for e in u["scal"]]
        self.scal = sc
        self.ir = IR()
        self.unknown = set()
        self.out = {}
        for p in ("light", "base"):
            ps = pack.get(p)
            if not ps:
                continue
            cbmap = {(s, r, c): (n, e) for s, r, c, n, e in ps["cb"]}
            t = Translator(self.ir, ps["asm"], ps["sig"], self._inputs(p), self._cb(cbmap))
            regs = t.run()
            o0 = regs.get("o0", [0.0] * 4)
            self.out[p] = {"rgb": o0[:3], "a": o0[3], "discard": t.discard}

    def input(self, name):
        return self.ir.op("in", name)

    def _inputs(self, p):
        sem_map = SEMANTICS[p]

        def f(sem, lane):
            if sem.startswith("SV_IsFrontFace"):
                return 1.0
            if sem.startswith("COLOR"):
                return 1.0
            pre = sem_map.get(sem)
            if pre is None:
                self.unknown.add(f"{p}:{sem}")
                return 0.0
            if pre == "uv" and lane >= 2:
                return 0.0
            if pre in ("L", "V", "Sky", "Tw") and lane == 3:
                return 1.0 if pre != "Tw" else 0.0
            if pre == "Nw" and lane == 3:
                return self.input("Nsign")
            return self.input(f"{pre}.{LANES[lane]}")
        return f

    def _cb(self, cbmap):
        def f(slot, reg, comp):
            e = cbmap.get((slot, reg, comp))
            if not e:
                return 0.0
            name, elem = e
            m = re.match(r"UniformPixelVectors?_(\d+)$", name)
            if m:
                i = int(m.group(1))
                return float(self.vec[i][elem % 4]) if i < len(self.vec) else 0.0
            m = re.match(r"UniformPixelScalar(s?)_(\d+)$", name)
            if m:
                i = int(m.group(2)) * 4 + elem % 4 if m.group(1) else int(m.group(2))   # LE3 packs 4 per float4, LE2 one each
                return float(self.scal[i]) if i < len(self.scal) else 0.0
            if name in ENGINE_INPUT:
                pre, w = ENGINE_INPUT[name]
                return self.input(f"{pre}.{LANES[elem % 4]}") if elem % 4 < 3 else w
            if name in ENGINE_CONST:
                return ENGINE_CONST[name]
            if name in ENGINE_VEC:
                return ENGINE_VEC[name][elem % 4]
            if "Matrix" in name or name in ("LocalToWorld", "WorldToLocal", "PreviousLocalToWorld"):
                return 1.0 if elem // 4 == elem % 4 else 0.0
            self.unknown.add(f"cb:{name}")
            return 0.0
        return f

    def roots(self):
        r = []
        for p in self.out.values():
            r += list(p["rgb"]) + [p["a"], p["discard"]]
        return r
