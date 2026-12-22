"""Phase 945: branch coverage analysis (branchcov).

branchcov(program, X, ...) executes a small program (cell array
of statement strings: assignments, 'if'/'else'/'end',
'while'/'end', 'assert') on each input row of X -- variables
x1..xd, or the 'Inputs' names -- with instrumentation.  It
reports branch coverage (decision outcomes taken over all
if/while sites), line coverage with per-line execution counts,
the uncovered branches by line, and MC/DC: for every compound
decision, which atomic conditions were shown to independently
affect the outcome by a pair of executions differing only in
that condition.  Compound conditions evaluate both sides so
every atomic value is recorded.
"""
import math
import re

_TOKEN_RE = re.compile(r"""
    \s*(?:(?P<num>\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)
          |(?P<ident>[A-Za-z_][A-Za-z0-9_]*)
          |(?P<op>\.\*|\./|\.\^|<=|>=|==|~=|&&|\|\||[-+*/^<>~=(),]))
    """, re.VERBOSE)
_PRECEDENCE = {"||": 1, "&&": 2, "<": 3, "<=": 3, ">": 3,
               ">=": 3, "==": 3, "~=": 3, "+": 4, "-": 4,
               "*": 5, "/": 5, ".*": 5, "./": 5}
_FUNCTIONS = {
    "abs": (1, lambda v: abs(v[0])),
    "sqrt": (1, lambda v: math.sqrt(v[0]) if v[0] >= 0
             else float("nan")),
    "exp": (1, lambda v: math.exp(v[0]) if v[0] < 709
            else float("inf")),
    "log": (1, lambda v: math.log(v[0]) if v[0] > 0
            else (float("-inf") if v[0] == 0
                  else float("nan"))),
    "sin": (1, lambda v: math.sin(v[0])),
    "cos": (1, lambda v: math.cos(v[0])),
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


class _ParseError(Exception):
    pass


def _tokenize(src):
    tokens, pos = [], 0
    while pos < len(src):
        if src[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_RE.match(src, pos)
        if not m:
            raise _ParseError(
                f"نویسهٔ ناشناخته در برنامه: {src[pos]!r}")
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
        self.tokens, self.pos = tokens, 0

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
            if value in ("pi", "true", "false", "Inf", "inf",
                         "NaN", "nan"):
                return ("num", {"pi": math.pi, "true": 1.0,
                                "false": 0.0,
                                "Inf": float("inf"),
                                "inf": float("inf"),
                                "NaN": float("nan"),
                                "nan": float("nan")}[value])
            if self.peek() == ("op", "("):
                if value not in _FUNCTIONS:
                    raise _ParseError(
                        f"تابع ناشناخته در برنامه: {value}")
                self.take()
                args = [self.expr(1)]
                while self.peek() == ("op", ","):
                    self.take()
                    args.append(self.expr(1))
                self.take("op", ")")
                if len(args) != _FUNCTIONS[value][0]:
                    raise _ParseError(
                        f"{value} {_FUNCTIONS[value][0]} "
                        "ورودی می‌خواهد")
                return ("call", value, tuple(args))
            return ("var", value)
        raise _ParseError("عبارت ناتمام یا نادرست است")


def _parse_expr(src):
    return _Parser(_tokenize(src)).parse()


def _parse_program(lines):
    pos = [0]

    def block(stoppers):
        stmts = []
        while pos[0] < len(lines):
            raw = lines[pos[0]].strip()
            line = pos[0] + 1
            head = raw.split(None, 1)[0] if raw else ""
            if head in stoppers:
                return stmts, head
            pos[0] += 1
            if not raw or raw.startswith("%"):
                continue
            if head == "if":
                cond = _parse_expr(raw[2:].strip())
                then, stop = block(("else", "end"))
                other = []
                if stop == "else":
                    pos[0] += 1
                    other, stop = block(("end",))
                if stop != "end":
                    raise _ParseError(
                        f"خط {line}: if بدون end بسته شد")
                pos[0] += 1
                stmts.append(("if", cond, then, other, line))
            elif head == "while":
                cond = _parse_expr(raw[5:].strip())
                body, stop = block(("end",))
                if stop != "end":
                    raise _ParseError(
                        f"خط {line}: while بدون end بسته شد")
                pos[0] += 1
                stmts.append(("while", cond, body, line))
            elif head == "assert":
                stmts.append(
                    ("assert", _parse_expr(raw[6:].strip()),
                     line))
            elif head in ("else", "end"):
                raise _ParseError(
                    f"خط {line}: {head} بدون if یا while")
            else:
                m = re.match(
                    r"^([A-Za-z_][A-Za-z0-9_]*)\s*=(?!=)\s*(.+)$",
                    raw)
                if not m:
                    raise _ParseError(
                        f"خط {line}: دستور شناخته نیست: {raw}")
                stmts.append(("assign", m.group(1),
                              _parse_expr(m.group(2)), line))
        return stmts, None

    stmts, stop = block(())
    if stop is not None:
        raise _ParseError("برنامه با else یا end اضافی تمام شد")
    return stmts


def _truthy(v):
    return v != 0 and not math.isnan(v)


def _divide(a, b):
    if b == 0:
        if a == 0 or math.isnan(a):
            return float("nan")
        return math.copysign(float("inf"), a) * \
            math.copysign(1.0, b)
    return a / b


def _evaluate(node, env):
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "var":
        if node[1] not in env:
            raise _ParseError(
                f"متغیر {node[1]} مقدار نگرفته است")
        return env[node[1]]
    if kind == "un":
        v = _evaluate(node[2], env)
        if node[1] == "-":
            return -v
        if node[1] == "~":
            return 0.0 if _truthy(v) else 1.0
        return v
    if kind == "call":
        vals = [_evaluate(a, env) for a in node[2]]
        try:
            return float(_FUNCTIONS[node[1]][1](vals))
        except (ValueError, OverflowError):
            return float("nan")
    op = node[1]
    a = _evaluate(node[2], env)
    b = _evaluate(node[3], env)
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


def _atomics(node):
    """Atomic conditions of a decision, in order of appearance."""
    if node[0] == "bin" and node[1] in ("&&", "||"):
        return _atomics(node[2]) + _atomics(node[3])
    if node[0] == "un" and node[1] == "~":
        return _atomics(node[2])
    return [node]


def _eval_condition(node, env, record):
    """Decision value; record collects atomic values in order.
    Both sides of && and || are evaluated so every atomic
    condition is observed for MC/DC."""
    if node[0] == "bin" and node[1] in ("&&", "||"):
        left = _eval_condition(node[2], env, record)
        right = _eval_condition(node[3], env, record)
        if node[1] == "&&":
            return left and right
        return left or right
    if node[0] == "un" and node[1] == "~":
        return not _eval_condition(node[2], env, record)
    value = _truthy(_evaluate(node, env))
    record.append(value)
    return value


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def branchcov(it, a):
        if len(a) < 2:
            raise EvalError(
                "branchcov دو ورودی می‌خواهد: [cov, info] = "
                "branchcov(program, X, 'Inputs', {...})")
        if not isinstance(a[0], CellArray):
            raise EvalError(
                "branchcov: program آرایهٔ سلولی رشته‌های "
                "دستور است؛ مثل {'if x1 > 0', 'y = 1', 'else', "
                "'y = -1', 'end'}")
        lines = []
        for row in a[0].data:
            for cell in row:
                text = H["text_of"](cell)
                if text is None:
                    raise EvalError(
                        "branchcov: هر دستور برنامه یک رشته است")
                lines.append(text)
        if not lines or len(lines) > 1000:
            raise EvalError(
                "branchcov: برنامه میان 1 و 1000 دستور دارد")
        if H["text_of"](a[1]) is not None:
            raise EvalError("branchcov: X ماتریس عددی است")
        X = H["as_array"](a[1])
        if np.iscomplexobj(X):
            raise EvalError("branchcov: X مختلط نیست")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.size == 0:
            raise EvalError(
                "branchcov: X ماتریس ناتهی است (هر سطر یک "
                "ورودی آزمون)")
        if X.shape[0] > 100000:
            raise EvalError(
                "branchcov: ورودی‌ها بیش از اندازه‌اند")
        opts = H["name_value"](
            "branchcov", list(a[2:]), ["Inputs"]) \
            if len(a) > 2 else {}
        if "Inputs" in opts:
            if not isinstance(opts["Inputs"], CellArray):
                raise EvalError(
                    "branchcov: Inputs آرایهٔ سلولی نام‌هاست")
            inputs = []
            for row in opts["Inputs"].data:
                for cell in row:
                    text = H["text_of"](cell)
                    if text is None or not re.match(
                            r"^[A-Za-z_][A-Za-z0-9_]*$", text):
                        raise EvalError(
                            "branchcov: Inputs نام‌های معتبرند")
                    inputs.append(text)
            if len(inputs) != X.shape[1]:
                raise EvalError(
                    "branchcov: Inputs به شمار ستون‌های X "
                    "نام دارد")
        else:
            inputs = [f"x{j + 1}" for j in range(X.shape[1])]
        try:
            program = _parse_program(lines)
        except _ParseError as e:
            raise EvalError(f"branchcov: {e}") from None

        # Decision sites and executable lines, in source order.
        sites = []            # (line, n_atomics)
        executable = []

        def collect(stmts):
            for stmt in stmts:
                kind = stmt[0]
                if kind == "assign":
                    executable.append(stmt[3])
                elif kind == "assert":
                    executable.append(stmt[2])
                elif kind == "if":
                    executable.append(stmt[4])
                    sites.append(
                        (stmt[4], len(_atomics(stmt[1]))))
                    collect(stmt[2])
                    collect(stmt[3])
                elif kind == "while":
                    executable.append(stmt[3])
                    sites.append(
                        (stmt[3], len(_atomics(stmt[1]))))
                    collect(stmt[2])

        collect(program)
        site_index = {line: i for i, (line, _) in
                      enumerate(sites)}
        true_counts = [0] * len(sites)
        false_counts = [0] * len(sites)
        records = [[] for _ in sites]   # (atomics tuple, outcome)
        line_counts = [0] * len(lines)
        assert_failures = [0]

        def run_block(stmts, env, steps):
            for stmt in stmts:
                steps[0] += 1
                if steps[0] > 100000:
                    raise EvalError(
                        "branchcov: اجرای یک ورودی از سقف "
                        "100000 دستور گذشت (حلقهٔ بی‌پایان؟)")
                kind = stmt[0]
                if kind == "assign":
                    line_counts[stmt[3] - 1] += 1
                    try:
                        env[stmt[1]] = _evaluate(stmt[2], env)
                    except _ParseError as e:
                        raise EvalError(
                            f"branchcov: خط {stmt[3]}: {e}"
                        ) from None
                elif kind == "assert":
                    line_counts[stmt[2] - 1] += 1
                    try:
                        value = _evaluate(stmt[1], env)
                    except _ParseError as e:
                        raise EvalError(
                            f"branchcov: خط {stmt[2]}: {e}"
                        ) from None
                    if not _truthy(value):
                        assert_failures[0] += 1
                elif kind == "if":
                    line_counts[stmt[4] - 1] += 1
                    record = []
                    try:
                        outcome = _eval_condition(
                            stmt[1], env, record)
                    except _ParseError as e:
                        raise EvalError(
                            f"branchcov: خط {stmt[4]}: {e}"
                        ) from None
                    idx = site_index[stmt[4]]
                    if outcome:
                        true_counts[idx] += 1
                    else:
                        false_counts[idx] += 1
                    records[idx].append(
                        (tuple(record), outcome))
                    run_block(stmt[2] if outcome else stmt[3],
                              env, steps)
                elif kind == "while":
                    while True:
                        steps[0] += 1
                        if steps[0] > 100000:
                            raise EvalError(
                                "branchcov: اجرای یک ورودی از "
                                "سقف 100000 دستور گذشت "
                                "(حلقهٔ بی‌پایان؟)")
                        line_counts[stmt[3] - 1] += 1
                        record = []
                        try:
                            outcome = _eval_condition(
                                stmt[1], env, record)
                        except _ParseError as e:
                            raise EvalError(
                                f"branchcov: خط {stmt[3]}: {e}"
                            ) from None
                        idx = site_index[stmt[3]]
                        if outcome:
                            true_counts[idx] += 1
                        else:
                            false_counts[idx] += 1
                        records[idx].append(
                            (tuple(record), outcome))
                        if not outcome:
                            break
                        run_block(stmt[2], env, steps)

        for row in X:
            env = {name: float(row[j])
                   for j, name in enumerate(inputs)}
            run_block(program, env, [0])

        covered_outcomes = sum(
            (1 if t > 0 else 0) + (1 if f > 0 else 0)
            for t, f in zip(true_counts, false_counts))
        branch_coverage = covered_outcomes / (2 * len(sites)) \
            if sites else 1.0
        lines_hit = sum(1 for line in executable
                        if line_counts[line - 1] > 0)
        line_coverage = lines_hit / len(executable) \
            if executable else 1.0
        uncovered = []
        for (line, _), t, f in zip(sites, true_counts,
                                   false_counts):
            if t == 0:
                uncovered.append(f"line {line}: true")
            if f == 0:
                uncovered.append(f"line {line}: false")

        mcdc_per_site = []
        independent_total = 0
        atomic_total = 0
        for idx, (line, n_atomic) in enumerate(sites):
            independent = 0
            seen = {}
            for atomics, outcome in records[idx]:
                seen.setdefault(atomics, outcome)
            keys = list(seen)
            for k in range(n_atomic):
                found = False
                for x in keys:
                    flipped = list(x)
                    if k >= len(flipped):
                        continue
                    flipped[k] = not flipped[k]
                    flipped = tuple(flipped)
                    if flipped in seen \
                            and seen[flipped] != seen[x]:
                        found = True
                        break
                if found:
                    independent += 1
            independent_total += independent
            atomic_total += n_atomic
            mcdc_per_site.append(
                independent / n_atomic if n_atomic else 1.0)
        mcdc_coverage = independent_total / atomic_total \
            if atomic_total else 1.0

        fields = ["branchCoverage", "lineCoverage",
                  "mcdcCoverage", "sites", "trueCounts",
                  "falseCounts", "mcdcPerSite", "lineCounts",
                  "uncoveredBranches", "nInputs",
                  "assertFailures"]
        row = {
            "branchCoverage": num(branch_coverage),
            "lineCoverage": num(line_coverage),
            "mcdcCoverage": num(mcdc_coverage),
            "sites": np.array(
                [[float(line) for line, _ in sites]]),
            "trueCounts": np.array([true_counts], dtype=float),
            "falseCounts": np.array(
                [false_counts], dtype=float),
            "mcdcPerSite": np.array([mcdc_per_site]),
            "lineCounts": np.array(
                [line_counts], dtype=float),
            "uncoveredBranches": CellArray([uncovered]),
            "nInputs": num(X.shape[0]),
            "assertFailures": num(assert_failures[0]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(branch_coverage), info])

    help_text = (
        "[cov, info] = branchcov(program, X, 'Inputs', {...})\n"
        "تحلیل پوشش شاخه: program آرایهٔ سلولی رشته‌های دستور است "
        "(انتساب، 'if' و 'else' و 'end'، 'while' و 'end' و "
        "'assert') و روی هر سطر ورودی X با ابزارگذاری اجرا می‌شود ــ "
        "متغیرها x1 تا xd یا نام‌های Inputs. پوشش شاخه (پیامدهای "
        "تصمیم گرفته‌شده از همهٔ سایت‌های if و while)، پوشش خط با "
        "شمارش اجرای هر خط، شاخه‌های ناپوشیده با شمارهٔ خط و MC/DC "
        "گزارش می‌شود: برای هر تصمیم مرکب، کدام شرط‌های اتمی با "
        "جفتی از اجراها که تنها در همان شرط فرق دارند اثر مستقلشان "
        "بر پیامد نشان داده شده است. شرط مرکب هر دو سو را ارزیابی "
        "می‌کند تا مقدار هر شرط اتمی ثبت شود.\n"
        "مثال: [cov, info] = branchcov({'if x1 > 0', 'y = 1', "
        "'else', 'y = -1', 'end'}, [1; -1])")
    return {"branchcov": (branchcov, help_text, (-1, 2),
                          "آزمون و راستی‌آزمایی")}
