"""Phase 935: symbolic execution (symexec).

symexec(program, ...) executes a small program -- a cell array of
statement strings: assignments 'y = expr', 'if cond' / 'else' /
'end', 'while cond' / 'end' (bounded unrolling), 'assume cond'
and 'assert cond' -- symbolically.  Values are affine forms over
the input variables (read-but-never-assigned names, or the
'Inputs' option); nonlinear subexpressions become opaque atoms.
Every branch forks a path carrying its path condition as linear
constraints, whose feasibility and witness input are decided by
an LP solver (HiGHS).  Infeasible branches are reported as
pruned paths, assert violations come with a concrete witness,
and paths whose condition involves opaque atoms are marked
unknown (feasible = -1) instead of guessed.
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
_FLIP = {"<": ">=", "<=": ">", ">": "<=", ">=": "<",
         "==": "~=", "~=": "=="}
_FUNCTIONS = {"abs", "sqrt", "exp", "log", "sin", "cos",
              "floor", "ceil", "min", "max"}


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
                return ("call", value, tuple(args))
            return ("var", value)
        raise _ParseError("عبارت ناتمام یا نادرست است")


def _parse_expr(src):
    return _Parser(_tokenize(src)).parse()


def _vars_read(node, acc):
    kind = node[0]
    if kind == "var":
        if node[1] not in acc:
            acc.append(node[1])
    elif kind == "un":
        _vars_read(node[2], acc)
    elif kind == "call":
        for arg in node[2]:
            _vars_read(arg, acc)
    elif kind == "bin":
        _vars_read(node[2], acc)
        _vars_read(node[3], acc)
    return acc


# Symbolic values: ("aff", {var: coeff}, const) or ("opaque", text)
def _aff(coeffs, const):
    coeffs = {v: c for v, c in coeffs.items() if c != 0}
    return ("aff", coeffs, float(const))


def _render_aff(value):
    if value[0] == "opaque":
        return value[1]
    terms = [f"{c:g}*{v}" for v, c in sorted(value[1].items())]
    terms.append(f"{value[2]:g}")
    return " + ".join(terms).replace("+ -", "- ")


def _render_node(node):
    kind = node[0]
    if kind == "num":
        v = node[1]
        return str(int(v)) if v == int(v) and abs(v) < 1e15 \
            else repr(v)
    if kind == "var":
        return node[1]
    if kind == "un":
        return f"{node[1]}({_render_node(node[2])})"
    if kind == "call":
        return (f"{node[1]}("
                + ", ".join(_render_node(a) for a in node[2])
                + ")")
    return (f"({_render_node(node[2])} {node[1]} "
            f"{_render_node(node[3])})")


def _sym_eval(node, env):
    kind = node[0]
    if kind == "num":
        return _aff({}, node[1])
    if kind == "var":
        if node[1] not in env:
            raise _ParseError(
                f"متغیر {node[1]} نه ورودی است نه مقدار گرفته")
        return env[node[1]]
    if kind == "un":
        v = _sym_eval(node[2], env)
        if node[1] == "+":
            return v
        if node[1] == "-" and v[0] == "aff":
            return _aff({k: -c for k, c in v[1].items()}, -v[2])
        return ("opaque", _render_node(node))
    if kind == "call":
        return ("opaque", _render_node(node))
    op = node[1]
    if op in ("<", "<=", ">", ">=", "==", "~=", "&&", "||"):
        return ("opaque", _render_node(node))
    a = _sym_eval(node[2], env)
    b = _sym_eval(node[3], env)
    if a[0] != "aff" or b[0] != "aff":
        return ("opaque", _render_node(node))
    if op in ("+", "-"):
        sign = 1 if op == "+" else -1
        coeffs = dict(a[1])
        for v, c in b[1].items():
            coeffs[v] = coeffs.get(v, 0) + sign * c
        return _aff(coeffs, a[2] + sign * b[2])
    if op in ("*", ".*"):
        if not a[1]:
            return _aff({v: c * a[2] for v, c in b[1].items()},
                        a[2] * b[2])
        if not b[1]:
            return _aff({v: c * b[2] for v, c in a[1].items()},
                        a[2] * b[2])
        return ("opaque", _render_node(node))
    if op in ("/", "./"):
        if not b[1] and b[2] != 0:
            return _aff({v: c / b[2] for v, c in a[1].items()},
                        a[2] / b[2])
        return ("opaque", _render_node(node))
    if op in ("^", ".^"):
        if not b[1] and b[2] == 0:
            return _aff({}, 1)
        if not b[1] and b[2] == 1:
            return a
        if not a[1] and not b[1]:
            try:
                return _aff({}, a[2] ** b[2])
            except (OverflowError, ZeroDivisionError):
                pass
        return ("opaque", _render_node(node))
    return ("opaque", _render_node(node))


def _constraint(node, env, polarity):
    """One comparison as constraint list, or None if not a plain
    comparison.  Constraint: (coeffs tuple, sense, rhs) meaning
    sum(coeff*var) sense rhs; ('unknown', text); ('false',)."""
    if node[0] == "un" and node[1] == "~":
        return _constraint(node[2], env, not polarity)
    if node[0] != "bin" or node[1] not in _FLIP:
        # A bare expression as condition means expr ~= 0.
        value = _sym_eval(node, env)
        if value[0] != "aff":
            text = _render_node(node)
            return [("unknown", text if polarity else "~" + text)]
        sense = "~=" if polarity else "=="
        return _linear(value, sense)
    sense = node[1] if polarity else _FLIP[node[1]]
    a = _sym_eval(node[2], env)
    b = _sym_eval(node[3], env)
    if a[0] != "aff" or b[0] != "aff":
        text = _render_node(node)
        return [("unknown", text if polarity else "~" + text)]
    coeffs = dict(a[1])
    for v, c in b[1].items():
        coeffs[v] = coeffs.get(v, 0) - c
    diff = _aff(coeffs, a[2] - b[2])
    return _linear(diff, sense)


def _linear(diff, sense):
    """diff (affine) sense 0 as constraints on the variables."""
    coeffs, const = diff[1], diff[2]
    if not coeffs:
        holds = {"<": const < 0, "<=": const <= 0,
                 ">": const > 0, ">=": const >= 0,
                 "==": const == 0, "~=": const != 0}[sense]
        return [] if holds else [("false",)]
    key = tuple(sorted(coeffs.items()))
    if sense == "~=":
        return [(key, "<", -const), (key, ">", -const)]
    return [(key, sense, -const)]


def _dnf(node, env, polarity):
    """Condition as DNF: list of conjunctions of constraints.
    A ~= constraint inside a conjunction splits it in two."""
    if node[0] == "un" and node[1] == "~":
        return _dnf(node[2], env, not polarity)
    if node[0] == "bin" and node[1] in ("&&", "||"):
        is_and = (node[1] == "&&") == polarity
        left = _dnf(node[2], env, polarity)
        right = _dnf(node[3], env, polarity)
        if not is_and:
            terms = left + right
        else:
            terms = [l + r for l in left for r in right]
        if len(terms) > 32:
            raise _ParseError(
                "شرط بیش از اندازه پیچیده است (جمله‌های DNF)")
        return terms
    base = _constraint(node, env, polarity)
    # Split ~= alternatives: each is its own term.
    if len(base) == 2 and base[0][1] == "<" \
            and base[1][1] == ">" and base[0][0] == base[1][0]:
        return [[base[0]], [base[1]]]
    return [base]


def _parse_program(lines):
    """Nested statement list.  Node kinds: assign, assume,
    assert, if (cond, then, else), while (cond, body).  Each
    node carries its 1-based source line."""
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
            elif head in ("assume", "assert"):
                cond = _parse_expr(raw[len(head):].strip())
                stmts.append((head, cond, line))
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


def _collect(stmts, reads, assigned):
    for stmt in stmts:
        kind = stmt[0]
        if kind == "assign":
            _vars_read(stmt[2], reads)
            if stmt[1] not in assigned:
                assigned.append(stmt[1])
        elif kind in ("assume", "assert"):
            _vars_read(stmt[1], reads)
        elif kind == "if":
            _vars_read(stmt[1], reads)
            _collect(stmt[2], reads, assigned)
            _collect(stmt[3], reads, assigned)
        elif kind == "while":
            _vars_read(stmt[1], reads)
            _collect(stmt[2], reads, assigned)


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def opt_int(opts, key, default, lo, hi):
        if key not in opts:
            return default
        arr = H["as_array"](opts[key])
        if np.iscomplexobj(arr) or arr.size != 1:
            raise EvalError(f"symexec: {key} عدد صحیح است")
        v = float(arr.ravel()[0])
        if v != int(v) or not lo <= v <= hi:
            raise EvalError(
                f"symexec: {key} عدد صحیح میان {lo} و {hi} است")
        return int(v)

    def symexec(it, a):
        if len(a) < 1:
            raise EvalError(
                "symexec یک ورودی می‌خواهد: [paths, info] = "
                "symexec(program, 'MaxPaths', n, 'Unroll', k)")
        if not isinstance(a[0], CellArray):
            raise EvalError(
                "symexec: program آرایهٔ سلولی رشته‌های دستور "
                "است؛ مثل {'if x > 0', 'y = x', 'else', "
                "'y = -x', 'end'}")
        lines = []
        for row in a[0].data:
            for cell in row:
                text = H["text_of"](cell)
                if text is None:
                    raise EvalError(
                        "symexec: هر دستور برنامه یک رشته است")
                lines.append(text)
        if not lines or len(lines) > 200:
            raise EvalError(
                "symexec: برنامه میان 1 و 200 دستور دارد")
        opts = H["name_value"](
            "symexec", list(a[1:]),
            ["Inputs", "MaxPaths", "Unroll"]) if len(a) > 1 else {}
        max_paths = opt_int(opts, "MaxPaths", 64, 1, 1024)
        unroll = opt_int(opts, "Unroll", 3, 0, 20)
        try:
            program = _parse_program(lines)
            reads, assigned = [], []
            _collect(program, reads, assigned)
        except _ParseError as e:
            raise EvalError(f"symexec: {e}") from None
        if "Inputs" in opts:
            if not isinstance(opts["Inputs"], CellArray):
                raise EvalError(
                    "symexec: Inputs آرایهٔ سلولی نام‌هاست")
            inputs = []
            for row in opts["Inputs"].data:
                for cell in row:
                    text = H["text_of"](cell)
                    if text is None or not re.match(
                            r"^[A-Za-z_][A-Za-z0-9_]*$", text):
                        raise EvalError(
                            "symexec: Inputs نام‌های معتبرند")
                    inputs.append(text)
        else:
            inputs = [v for v in reads if v not in assigned]
        if len(inputs) > 50:
            raise EvalError("symexec: ورودی‌ها بیش از اندازه‌اند")
        missing = [v for v in reads
                   if v not in assigned and v not in inputs]
        if missing:
            raise EvalError(
                "symexec: متغیرهای خوانده‌شده نه ورودی‌اند نه "
                "مقدار گرفته‌اند: " + " و ".join(missing))

        from scipy.optimize import linprog
        index = {v: i for i, v in enumerate(inputs)}
        lp_cache = {}

        def feasible(constraints):
            """(1 feasible / 0 infeasible / -1 unknown, witness).
            Unknown (opaque) constraints downgrade a feasible
            linear part to unknown; a false constant or an
            infeasible linear part decides infeasibility."""
            key = tuple(constraints)
            if key in lp_cache:
                return lp_cache[key]
            unknown = any(c[0] == "unknown" for c in constraints)
            if any(c[0] == "false" for c in constraints):
                result = (0, None)
                lp_cache[key] = result
                return result
            rows_ub, rhs_ub, rows_eq, rhs_eq = [], [], [], []
            for c in constraints:
                if c[0] == "unknown":
                    continue
                coeffs, sense, rhs = c
                row = np.zeros(len(inputs))
                for var, coef in coeffs:
                    row[index[var]] = coef
                # Strictness margin: comfortably above the LP
                # solver's own feasibility tolerance, so a
                # boundary point cannot leak across a strict
                # inequality and fabricate a violation.
                eps = 1e-6 * (1 + abs(rhs))
                if sense == "<=":
                    rows_ub.append(row); rhs_ub.append(rhs)
                elif sense == "<":
                    rows_ub.append(row); rhs_ub.append(rhs - eps)
                elif sense == ">=":
                    rows_ub.append(-row); rhs_ub.append(-rhs)
                elif sense == ">":
                    rows_ub.append(-row)
                    rhs_ub.append(-rhs - eps)
                elif sense == "==":
                    rows_eq.append(row); rhs_eq.append(rhs)
            if not inputs:
                result = (-1 if unknown else 1,
                          np.zeros(0))
                lp_cache[key] = result
                return result
            res = linprog(
                np.zeros(len(inputs)),
                A_ub=np.array(rows_ub) if rows_ub else None,
                b_ub=np.array(rhs_ub) if rhs_ub else None,
                A_eq=np.array(rows_eq) if rows_eq else None,
                b_eq=np.array(rhs_eq) if rhs_eq else None,
                bounds=[(None, None)] * len(inputs),
                method="highs")
            if res.status == 2:
                result = (0, None)
            elif res.status == 0:
                witness = np.where(
                    np.abs(res.x) < 1e-9, 0.0, res.x)
                result = (-1 if unknown else 1, witness)
            else:
                result = (-1, None)
            lp_cache[key] = result
            return result

        def cond_text(constraints):
            texts = []
            for c in constraints:
                if c[0] == "unknown":
                    texts.append(c[1])
                elif c[0] == "false":
                    texts.append("false")
                else:
                    lhs = " + ".join(
                        f"{coef:g}*{var}"
                        for var, coef in c[0]).replace("+ -", "- ")
                    texts.append(f"{lhs} {c[1]} {c[2]:g}")
            return texts

        # State: env, constraints, condition texts, assert
        # records (line, violated, witness), completed flag.
        def fresh_state():
            env = {v: _aff({v: 1.0}, 0) for v in inputs}
            return {"env": env, "constraints": [], "texts": [],
                    "asserts": [], "completed": 1}

        def clone(state):
            return {"env": dict(state["env"]),
                    "constraints": list(state["constraints"]),
                    "texts": list(state["texts"]),
                    "asserts": list(state["asserts"]),
                    "completed": state["completed"]}

        def fork(state, cond_node, polarity, rest):
            """Yield terminal states after assuming cond (or its
            negation) and running rest."""
            try:
                terms = _dnf(cond_node, state["env"], polarity)
            except _ParseError as e:
                raise EvalError(f"symexec: {e}") from None
            for term in terms:
                child = clone(state)
                child["constraints"] += term
                child["texts"] += cond_text(term)
                status, _ = feasible(child["constraints"])
                if status == 0:
                    child["completed"] = 0
                    yield child
                else:
                    yield from run_seq(rest, child)

        def run_seq(stmts, state):
            i = 0
            while i < len(stmts):
                stmt = stmts[i]
                kind = stmt[0]
                rest = stmts[i + 1:]
                if kind == "assign":
                    try:
                        state["env"][stmt[1]] = _sym_eval(
                            stmt[2], state["env"])
                    except _ParseError as e:
                        raise EvalError(f"symexec: {e}") from None
                    i += 1
                    continue
                if kind == "assume":
                    yield from fork(state, stmt[1], True, rest)
                    return
                if kind == "assert":
                    violated, witness = 0, None
                    try:
                        neg_terms = _dnf(
                            stmt[1], state["env"], False)
                    except _ParseError as e:
                        raise EvalError(
                            f"symexec: {e}") from None
                    for term in neg_terms:
                        status, wit = feasible(
                            state["constraints"] + term)
                        if status == 1:
                            violated, witness = 1, wit
                            break
                        if status == -1 and violated == 0:
                            violated = -1
                    state["asserts"].append(
                        (stmt[2], violated, witness))
                    yield from fork(state, stmt[1], True, rest)
                    return
                if kind == "if":
                    yield from fork(
                        state, stmt[1], True,
                        list(stmt[2]) + rest)
                    yield from fork(
                        state, stmt[1], False,
                        list(stmt[3]) + rest)
                    return
                if kind == "while":
                    cond, body, line = stmt[1], stmt[2], stmt[3]
                    budget = stmt[4] if len(stmt) > 4 else unroll
                    yield from fork(state, cond, False, rest)
                    if budget > 0:
                        again = ("while", cond, body, line,
                                 budget - 1)
                        yield from fork(
                            state, cond, True,
                            list(body) + [again] + rest)
                    else:
                        # Entering once more may be feasible but
                        # the unrolling budget is spent: report
                        # the truncated path, do not force exit.
                        try:
                            terms = _dnf(
                                cond, state["env"], True)
                        except _ParseError as e:
                            raise EvalError(
                                f"symexec: {e}") from None
                        for term in terms:
                            child = clone(state)
                            child["constraints"] += term
                            child["texts"] += cond_text(term)
                            status, _ = feasible(
                                child["constraints"])
                            if status != 0:
                                child["completed"] = -1
                                yield child
                    return
                raise EvalError("symexec: دستور داخلی ناشناخته")
            yield state

        terminals = []
        truncated = 0
        for state in run_seq(program, fresh_state()):
            if len(terminals) >= max_paths:
                truncated = 1
                break
            terminals.append(state)

        fields = ["condition", "feasible", "witness",
                  "completed", "violated", "violationWitness",
                  "env", "nAsserts"]
        rows = []
        n_feasible = n_infeasible = n_unknown = 0
        n_violations = 0
        for state in terminals:
            status, witness = feasible(state["constraints"])
            if status == 1:
                n_feasible += 1
            elif status == 0:
                n_infeasible += 1
            else:
                n_unknown += 1
            violated = 0
            violation_witness = np.zeros((1, 0))
            for line, v, wit in state["asserts"]:
                if v == 1:
                    violated = 1
                    if wit is not None:
                        violation_witness = np.array([wit])
                    break
                if v == -1:
                    violated = -1
            if violated == 1:
                n_violations += 1
            env_texts = [
                f"{name} = {_render_aff(state['env'][name])}"
                for name in sorted(state["env"])
                if name not in inputs]
            rows.append({
                "condition": CellArray([state["texts"]]),
                "feasible": num(status),
                "witness": (np.array([witness])
                            if witness is not None
                            and len(inputs)
                            else np.zeros((1, 0))),
                "completed": num(state["completed"]),
                "violated": num(violated),
                "violationWitness": violation_witness,
                "env": CellArray([env_texts]),
                "nAsserts": num(len(state["asserts"])),
            })
        paths = StructArray(fields, [rows])
        info_fields = ["nPaths", "nFeasible", "nInfeasible",
                       "nUnknown", "nViolations", "inputs",
                       "truncated", "unroll"]
        info = StructArray(info_fields, [[{
            "nPaths": num(len(terminals)),
            "nFeasible": num(n_feasible),
            "nInfeasible": num(n_infeasible),
            "nUnknown": num(n_unknown),
            "nViolations": num(n_violations),
            "inputs": CellArray([inputs]),
            "truncated": num(truncated),
            "unroll": num(unroll),
        }]])
        return multi_out(it, [paths, info])

    help_text = (
        "[paths, info] = symexec(program, 'Inputs', {...}, "
        "'MaxPaths', n, 'Unroll', k)\n"
        "اجرای نمادین برنامهٔ کوچک: program آرایهٔ سلولی رشته‌های "
        "دستور است ــ انتساب 'y = expr'، شاخهٔ 'if cond' و 'else' و "
        "'end'، حلقهٔ 'while cond' و 'end' با بازکردن محدود Unroll "
        "باری، و 'assume cond' و 'assert cond'. مقدارها فرم‌های آفین "
        "روی متغیرهای ورودی‌اند (نام‌هایی که خوانده می‌شوند و هرگز "
        "مقدار نمی‌گیرند، یا گزینهٔ Inputs) و زیرعبارت غیرخطی اتم "
        "مبهم می‌شود. هر شاخه مسیری با شرط مسیرش به صورت قیدهای خطی "
        "می‌سازد که امکان‌پذیری و ورودی شاهدش با حل‌کنندهٔ LP "
        "(HiGHS) تعیین می‌شود؛ شاخهٔ ناممکن مسیر هرس‌شده گزارش "
        "می‌شود، نقض assert شاهد عینی دارد و مسیری که شرطش اتم مبهم "
        "دارد نامشخص (feasible برابر -1) علامت می‌خورد نه حدس. "
        "paths ساختاری از شرط، امکان‌پذیری، شاهد، نقض و محیط نهایی "
        "هر مسیر است.\n"
        "مثال: [paths, info] = symexec({'if x > 0', 'y = x', "
        "'else', 'y = -x', 'end', 'assert y >= 0'})")
    return {"symexec": (symexec, help_text, (-1, 2),
                        "آزمون و راستی‌آزمایی")}
