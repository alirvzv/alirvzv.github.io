"""Phase 934: mutation testing (muttest).

muttest(expr, X, Y, ...) parses an arithmetic expression in the
row input x (x(1), x(2), ...; bare x means x(1)), generates
mutants with the classic operators -- arithmetic replacement
(+<->-, *<->/, ^->*), relational replacement (<-><=, ==<->~=,
...), logical replacement (&&<->||), constant perturbation
(c+1, c-1), unary-operator deletion and variable-index shift --
and runs every mutant against the test suite (rows of X, oracle
outputs Y).  A mutant is killed when some test output differs
from the oracle beyond Tol (scaled) or the mutant errors where
the original did not.  The mutation score is killed/total;
survivors are listed so weak tests can be strengthened.  The
original expression must pass the whole suite first.
"""
import math
import re

_TOKEN_RE = re.compile(r"""
    \s*(?:(?P<num>\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)
          |(?P<ident>[A-Za-z_][A-Za-z0-9_]*)
          |(?P<op>\.\*|\./|\.\^|<=|>=|==|~=|&&|\|\||[-+*/^<>~(),]))
    """, re.VERBOSE)

_FUNCTIONS = {
    "abs": (1, lambda v: abs(v[0])),
    "sqrt": (1, lambda v: math.sqrt(v[0]) if v[0] >= 0
             else float("nan")),
    "exp": (1, lambda v: math.exp(v[0]) if v[0] < 709
            else float("inf")),
    "log": (1, lambda v: math.log(v[0]) if v[0] > 0
            else (float("-inf") if v[0] == 0 else float("nan"))),
    "sin": (1, lambda v: math.sin(v[0])),
    "cos": (1, lambda v: math.cos(v[0])),
    "tan": (1, lambda v: math.tan(v[0])),
    "floor": (1, lambda v: float(math.floor(v[0]))),
    "ceil": (1, lambda v: float(math.ceil(v[0]))),
    "round": (1, lambda v: float(math.floor(v[0] + 0.5))),
    "sign": (1, lambda v: float((v[0] > 0) - (v[0] < 0))),
    "min": (2, lambda v: min(v)),
    "max": (2, lambda v: max(v)),
    "mod": (2, lambda v: v[0] if v[1] == 0 else v[0] % v[1]),
    "rem": (2, lambda v: float("nan") if v[1] == 0
            else math.fmod(v[0], v[1])),
}
_CONSTANTS = {"pi": math.pi, "true": 1.0, "false": 0.0,
              "Inf": float("inf"), "inf": float("inf"),
              "NaN": float("nan"), "nan": float("nan")}
_PRECEDENCE = {"||": 1, "&&": 2, "<": 3, "<=": 3, ">": 3,
               ">=": 3, "==": 3, "~=": 3, "+": 4, "-": 4,
               "*": 5, "/": 5, ".*": 5, "./": 5}
_MUTATE_OP = {
    "+": ("-", "AOR"), "-": ("+", "AOR"), "*": ("/", "AOR"),
    "/": ("*", "AOR"), "^": ("*", "AOR"), ".^": (".*", "AOR"),
    ".*": ("./", "AOR"), "./": (".*", "AOR"),
    "<": ("<=", "ROR"), "<=": ("<", "ROR"), ">": (">=", "ROR"),
    ">=": (">", "ROR"), "==": ("~=", "ROR"), "~=": ("==", "ROR"),
    "&&": ("||", "LOR"), "||": ("&&", "LOR"),
}


class _ParseError(Exception):
    pass


def _tokenize(src):
    tokens = []
    pos = 0
    while pos < len(src):
        if src[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_RE.match(src, pos)
        if not m:
            raise _ParseError(f"نویسهٔ ناشناخته در عبارت: {src[pos]!r}")
        pos = m.end()
        if m.group("num") is not None:
            tokens.append(("num", float(m.group("num"))))
        elif m.group("ident") is not None:
            tokens.append(("ident", m.group("ident")))
        else:
            tokens.append(("op", m.group("op")))
    tokens.append(("end", ""))
    return tokens


class _Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos]

    def take(self, kind=None, value=None):
        tok = self.tokens[self.pos]
        if kind is not None and tok[0] != kind:
            raise _ParseError(f"«{value or kind}» انتظار می‌رفت")
        if value is not None and tok[1] != value:
            raise _ParseError(f"«{value}» انتظار می‌رفت")
        self.pos += 1
        return tok

    def parse(self):
        node = self.expr(1)
        if self.peek()[0] != "end":
            raise _ParseError("عبارت اضافی پس از پایان عبارت")
        return node

    def expr(self, min_prec):
        left = self.unary()
        while True:
            kind, value = self.peek()
            if kind != "op" or value not in _PRECEDENCE \
                    or _PRECEDENCE[value] < min_prec:
                return left
            self.take()
            right = self.expr(_PRECEDENCE[value] + 1)
            left = ("bin", value, left, right)

    def unary(self):
        kind, value = self.peek()
        if kind == "op" and value in ("-", "~", "+"):
            self.take()
            return ("un", value, self.unary())
        return self.power()

    def power(self):
        base = self.primary()
        kind, value = self.peek()
        if kind == "op" and value in ("^", ".^"):
            self.take()
            return ("bin", value, base, self.unary())
        return base

    def primary(self):
        kind, value = self.take()
        if kind == "num":
            return ("num", value)
        if kind == "op" and value == "(":
            node = self.expr(1)
            self.take("op", ")")
            return node
        if kind == "ident":
            if value in _CONSTANTS:
                return ("num", _CONSTANTS[value])
            if value == "x":
                if self.peek() == ("op", "("):
                    self.take()
                    idx = self.take("num")[1]
                    if idx != int(idx) or idx < 1:
                        raise _ParseError(
                            "اندیس x عدد صحیح مثبت است: x(1)")
                    self.take("op", ")")
                    return ("var", int(idx))
                return ("var", 1)
            if value in _FUNCTIONS:
                self.take("op", "(")
                args = [self.expr(1)]
                while self.peek() == ("op", ","):
                    self.take()
                    args.append(self.expr(1))
                self.take("op", ")")
                want = _FUNCTIONS[value][0]
                if len(args) != want:
                    raise _ParseError(
                        f"{value} {want} ورودی می‌خواهد")
                return ("call", value, tuple(args))
            raise _ParseError(
                f"نام ناشناخته در عبارت: {value} (فقط x و "
                "تابع‌های abs و sqrt و min و مانند آن)")
        raise _ParseError("عبارت ناتمام یا نادرست است")


def _render(node):
    kind = node[0]
    if kind == "num":
        v = node[1]
        return str(int(v)) if v == int(v) and abs(v) < 1e15 \
            else repr(v)
    if kind == "var":
        return f"x({node[1]})"
    if kind == "un":
        return f"{node[1]}({_render(node[2])})"
    if kind == "call":
        return (f"{node[1]}("
                + ", ".join(_render(a) for a in node[2]) + ")")
    return f"({_render(node[2])} {node[1]} {_render(node[3])})"


def _truthy(v):
    return v != 0 and not math.isnan(v)


def _divide(a, b):
    if b == 0:
        if a == 0 or math.isnan(a):
            return float("nan")
        return math.copysign(float("inf"), a) * \
            math.copysign(1.0, b)
    return a / b


def _evaluate(node, row):
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "var":
        if node[1] > len(row):
            raise IndexError("x index")
        return row[node[1] - 1]
    if kind == "un":
        v = _evaluate(node[2], row)
        if node[1] == "-":
            return -v
        if node[1] == "~":
            return 0.0 if _truthy(v) else 1.0
        return v
    if kind == "call":
        vals = [_evaluate(a, row) for a in node[2]]
        try:
            return float(_FUNCTIONS[node[1]][1](vals))
        except (ValueError, OverflowError):
            return float("nan")
    op, left, right = node[1], node[2], node[3]
    a = _evaluate(left, row)
    b = _evaluate(right, row)
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op in ("*", ".*"):
        return a * b
    if op in ("/", "./"):
        return _divide(a, b)
    if op in ("^", ".^"):
        try:
            out = a ** b
        except (OverflowError, ZeroDivisionError):
            return float("inf") if a != 0 else float("nan")
        return float("nan") if isinstance(out, complex) else out
    if op == "<":
        return 1.0 if a < b else 0.0
    if op == "<=":
        return 1.0 if a <= b else 0.0
    if op == ">":
        return 1.0 if a > b else 0.0
    if op == ">=":
        return 1.0 if a >= b else 0.0
    if op == "==":
        return 1.0 if a == b else 0.0
    if op == "~=":
        return 1.0 if a != b else 0.0
    if op == "&&":
        return 1.0 if _truthy(a) and _truthy(b) else 0.0
    if op == "||":
        return 1.0 if _truthy(a) or _truthy(b) else 0.0
    raise _ParseError(f"عملگر ناشناخته {op}")


def _mutants(node, dim):
    """(kind, mutated node) for every single mutation of node."""
    kind = node[0]
    out = []
    if kind == "num":
        if math.isfinite(node[1]):
            out.append(("CONST", ("num", node[1] + 1)))
            out.append(("CONST", ("num", node[1] - 1)))
    elif kind == "var":
        if node[1] < dim:
            out.append(("INDEX", ("var", node[1] + 1)))
    elif kind == "un":
        if node[1] in ("-", "~"):
            out.append(("UNARY", node[2]))
        for k, sub in _mutants(node[2], dim):
            out.append((k, ("un", node[1], sub)))
    elif kind == "call":
        for i, arg in enumerate(node[2]):
            for k, sub in _mutants(arg, dim):
                args = list(node[2])
                args[i] = sub
                out.append((k, ("call", node[1], tuple(args))))
    elif kind == "bin":
        if node[1] in _MUTATE_OP:
            new_op, k = _MUTATE_OP[node[1]]
            out.append((k, ("bin", new_op, node[2], node[3])))
        for k, sub in _mutants(node[2], dim):
            out.append((k, ("bin", node[1], sub, node[3])))
        for k, sub in _mutants(node[3], dim):
            out.append((k, ("bin", node[1], node[2], sub)))
    return out


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def matrix(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"muttest: {name} ماتریس عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"muttest: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.size == 0:
            raise EvalError(f"muttest: {name} ماتریس ناتهی است")
        return arr

    def muttest(it, a):
        if len(a) < 3:
            raise EvalError(
                "muttest سه ورودی می‌خواهد: [score, info] = "
                "muttest(expr, X, Y, 'Tol', t)")
        expr = H["text_of"](a[0])
        if expr is None:
            raise EvalError(
                "muttest: expr رشتهٔ عبارت در x است؛ مثل "
                "'x(1) + x(2) * 2'")
        X = matrix(a[1], "X")
        Y = matrix(a[2], "Y")
        if Y.size != X.shape[0]:
            raise EvalError(
                "muttest: Y به شمار سطرهای X مقدار اوراکل دارد")
        Y = Y.ravel()
        if X.shape[0] > 100000 or X.shape[1] > 1000:
            raise EvalError("muttest: مجموعهٔ آزمون بیش از اندازه است")
        opts = H["name_value"](
            "muttest", list(a[3:]), ["Tol"]) if len(a) > 3 else {}
        tol = 1e-9
        if "Tol" in opts:
            arr = H["as_array"](opts["Tol"])
            if np.iscomplexobj(arr) or arr.size != 1:
                raise EvalError("muttest: Tol عدد نامنفی است")
            tol = float(arr.ravel()[0])
            if not np.isfinite(tol) or tol < 0:
                raise EvalError("muttest: Tol عدد نامنفی است")
        try:
            tree = _Parser(_tokenize(expr)).parse()
        except _ParseError as e:
            raise EvalError(f"muttest: {e}") from None
        dim = X.shape[1]
        rows = [[float(v) for v in row] for row in X]

        def run_all(node):
            outs = []
            for row in rows:
                try:
                    outs.append(_evaluate(node, row))
                except IndexError:
                    outs.append(None)
            return outs

        def differs(out, oracle):
            if out is None:
                return True
            if math.isnan(out) and math.isnan(oracle):
                return False
            if math.isinf(out) or math.isinf(oracle):
                return out != oracle
            return abs(out - oracle) > tol * (1 + abs(oracle))

        original = run_all(tree)
        bad = [i + 1 for i, out in enumerate(original)
               if differs(out, Y[i])]
        if bad:
            raise EvalError(
                "muttest: عبارت اصلی در آزمون‌های "
                + " و ".join(str(i) for i in bad[:5])
                + " با اوراکل نمی‌خواند؛ نخست مجموعهٔ آزمون را "
                "درست کن")

        seen = {_render(tree)}
        mutants = []
        for kind, node in _mutants(tree, dim):
            text = _render(node)
            if text in seen:
                continue
            seen.add(text)
            mutants.append((kind, node, text))
        truncated = 0
        if len(mutants) > 500:
            truncated = len(mutants) - 500
            mutants = mutants[:500]

        kill_matrix = np.zeros((len(mutants), len(rows)))
        killed = []
        for m, (kind, node, text) in enumerate(mutants):
            outs = run_all(node)
            for i, out in enumerate(outs):
                if differs(out, Y[i]):
                    kill_matrix[m, i] = 1
            killed.append(bool(kill_matrix[m].any()))
        n_killed = int(sum(killed))
        score = n_killed / len(mutants) if mutants else float("nan")
        survivors = [text for (kind, node, text), k
                     in zip(mutants, killed) if not k]
        fields = ["nMutants", "nKilled", "nSurvived", "mutants",
                  "operators", "killed", "survivors", "killMatrix",
                  "originalOut", "truncated", "tol"]
        row = {
            "nMutants": num(len(mutants)),
            "nKilled": num(n_killed),
            "nSurvived": num(len(mutants) - n_killed),
            "mutants": CellArray(
                [[text for _, _, text in mutants]]),
            "operators": CellArray(
                [[kind for kind, _, _ in mutants]]),
            "killed": np.array(
                [[1.0 if k else 0.0 for k in killed]]),
            "survivors": CellArray([survivors]),
            "killMatrix": kill_matrix,
            "originalOut": np.array(
                [[float(v)] for v in original]),
            "truncated": num(truncated),
            "tol": num(tol),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(score), info])

    help_text = (
        "[score, info] = muttest(expr, X, Y, 'Tol', t)\n"
        "آزمون جهش: عبارت حسابی expr در ورودی سطری x (یعنی x(1) و "
        "x(2) و مانند آن؛ x تنها یعنی x(1)) تجزیه و جهش‌یافته‌هایش با "
        "عملگرهای کلاسیک ساخته می‌شوند ــ جایگزینی حسابی (+ و -، * و "
        "/، توان به ضرب)، جایگزینی رابطه‌ای (< به <= و == به ~= و "
        "مانند آن)، جایگزینی منطقی (&& به ||)، آشفتن ثابت (c+1 و "
        "c-1)، حذف عملگر یکانی و جابه‌جایی اندیس متغیر. هر جهش‌یافته "
        "روی مجموعهٔ آزمون (سطرهای X با خروجی اوراکل Y) اجرا می‌شود؛ "
        "کشته‌شده آن است که در آزمونی از اوراکل بیش از Tol مقیاس‌شده "
        "دور شود یا خطا دهد. نمرهٔ جهش نسبت کشته‌شده به کل است و "
        "بازماندگان در info فهرست می‌شوند تا آزمون‌های ضعیف تقویت "
        "شوند. عبارت اصلی باید نخست کل مجموعه را بگذراند.\n"
        "مثال: [score, info] = muttest('x(1) + x(2) * 2', "
        "[1 2; 3 4], [5; 11])")
    return {"muttest": (muttest, help_text, (-1, 2),
                        "آزمون و راستی‌آزمایی")}
