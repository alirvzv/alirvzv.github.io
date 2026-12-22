"""Phase 937: CTL model checking (ctlcheck).

ctlcheck(trans, labels, formula, ...) evaluates a CTL formula on
a finite Kripke structure: trans is the adjacency matrix (every
state needs a successor, as CTL semantics require), labels(i,j)
says whether atomic proposition j holds in state i (named p1,
p2, ... or by the 'Props' option).  The formula language has
~, &, |, ->, EX, AX, EF, AF, EG, AG, E[f U g], A[f U g],
E[f R g] and A[f R g], evaluated by the standard least/greatest
fixpoint characterisations.  The result is the logical column
of satisfying states; with 'Init', a witness path (EF/EU), a
counterexample path (AG) or a lasso (EG/AF) is returned when
one exists.
"""
import re
from collections import deque

_TOKEN_RE = re.compile(r"""
    \s*(?:(?P<arrow>->|=>)
          |(?P<ident>[A-Za-z_][A-Za-z0-9_]*)
          |(?P<op>[~&|()\[\]]))
    """, re.VERBOSE)
_TEMPORAL = {"EX", "AX", "EF", "AF", "EG", "AG"}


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
                f"نویسهٔ ناشناخته در فرمول: {src[pos]!r}")
        pos = m.end()
        if m.group("arrow"):
            tokens.append(("op", "->"))
        elif m.group("ident"):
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
        node = self.implies()
        if self.peek()[0] != "end":
            raise _ParseError("عبارت اضافی پس از پایان فرمول")
        return node

    def implies(self):
        left = self.disjunction()
        if self.peek() == ("op", "->"):
            self.take()
            return ("implies", left, self.implies())
        return left

    def disjunction(self):
        left = self.conjunction()
        while self.peek() == ("op", "|"):
            self.take()
            left = ("or", left, self.conjunction())
        return left

    def conjunction(self):
        left = self.unary()
        while self.peek() == ("op", "&"):
            self.take()
            left = ("and", left, self.unary())
        return left

    def unary(self):
        kind, value = self.peek()
        if kind == "op" and value == "~":
            self.take()
            return ("not", self.unary())
        if kind == "ident" and value in _TEMPORAL:
            self.take()
            return (value, self.unary())
        if kind == "ident" and value in ("E", "A"):
            self.take()
            self.take("op", "[")
            left = self.implies()
            op_kind, op = self.take("ident")
            if op not in ("U", "R"):
                raise _ParseError(
                    "درون کروشه U (تا) یا R (رها) می‌آید: "
                    "E[f U g]")
            right = self.implies()
            self.take("op", "]")
            return (value + op, left, right)
        return self.primary()

    def primary(self):
        kind, value = self.take()
        if kind == "op" and value == "(":
            node = self.implies()
            self.take("op", ")")
            return node
        if kind == "ident":
            if value in ("true", "false"):
                return (value,)
            return ("prop", value)
        raise _ParseError("فرمول ناتمام یا نادرست است")


def _render(node):
    kind = node[0]
    if kind in ("true", "false"):
        return kind
    if kind == "prop":
        return node[1]
    if kind == "not":
        return f"~({_render(node[1])})"
    if kind in _TEMPORAL:
        return f"{kind}({_render(node[1])})"
    if kind in ("EU", "AU", "ER", "AR"):
        return (f"{kind[0]}[{_render(node[1])} {kind[1]} "
                f"{_render(node[2])}]")
    symbol = {"and": "&", "or": "|", "implies": "->"}[kind]
    return f"({_render(node[1])} {symbol} {_render(node[2])})"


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
            raise EvalError(f"ctlcheck: {name} ماتریس عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            raise EvalError(f"ctlcheck: {name} مختلط نیست")
        return np.asarray(arr, dtype=float)

    def ctlcheck(it, a):
        if len(a) < 3:
            raise EvalError(
                "ctlcheck سه ورودی می‌خواهد: [sat, info] = "
                "ctlcheck(trans, labels, formula, 'Init', s)")
        trans = matrix(a[0], "trans")
        if trans.ndim != 2 or trans.shape[0] != trans.shape[1] \
                or trans.shape[0] == 0:
            raise EvalError(
                "ctlcheck: trans ماتریس مربعی ناتهی مجاورت است")
        n = trans.shape[0]
        if n > 5000:
            raise EvalError("ctlcheck: حالت‌ها بیش از اندازه‌اند")
        if not np.all(np.isfinite(trans)):
            raise EvalError("ctlcheck: trans متناهی است")
        succ = [[j for j in range(n) if trans[i, j] != 0]
                for i in range(n)]
        dead = [i + 1 for i in range(n) if not succ[i]]
        if dead:
            raise EvalError(
                "ctlcheck: هر حالت جانشین می‌خواهد (معنای CTL)؛ "
                "حالت‌های بی‌جانشین: "
                + " و ".join(str(d) for d in dead[:5]))
        pred = [[] for _ in range(n)]
        for i in range(n):
            for j in succ[i]:
                pred[j].append(i)
        labels = matrix(a[1], "labels")
        if labels.ndim != 2 or labels.shape[0] != n \
                or labels.shape[1] == 0:
            raise EvalError(
                "ctlcheck: labels ماتریس حالت×گزاره است")
        formula = H["text_of"](a[2])
        if formula is None:
            raise EvalError(
                "ctlcheck: formula رشتهٔ فرمول CTL است؛ مثل "
                "'AG (EF p1)'")
        opts = H["name_value"](
            "ctlcheck", list(a[3:]),
            ["Props", "Init"]) if len(a) > 3 else {}
        if "Props" in opts:
            if not isinstance(opts["Props"], CellArray):
                raise EvalError(
                    "ctlcheck: Props آرایهٔ سلولی نام‌هاست")
            props = []
            for row in opts["Props"].data:
                for cell in row:
                    text = H["text_of"](cell)
                    if text is None:
                        raise EvalError(
                            "ctlcheck: Props نام‌های رشته‌ای‌اند")
                    props.append(text)
            if len(props) != labels.shape[1]:
                raise EvalError(
                    "ctlcheck: Props به شمار ستون‌های labels "
                    "نام دارد")
        else:
            props = [f"p{j + 1}"
                     for j in range(labels.shape[1])]
        init = None
        if "Init" in opts:
            arr = H["as_array"](opts["Init"])
            if np.iscomplexobj(arr) or arr.size != 1:
                raise EvalError("ctlcheck: Init اندیس حالت است")
            v = float(arr.ravel()[0])
            if v != int(v) or not 1 <= v <= n:
                raise EvalError(
                    f"ctlcheck: Init اندیس حالت میان 1 و {n} است")
            init = int(v) - 1
        try:
            tree = _Parser(_tokenize(formula)).parse()
        except _ParseError as e:
            raise EvalError(f"ctlcheck: {e}") from None

        prop_sets = {props[j]: {i for i in range(n)
                                 if labels[i, j] != 0}
                     for j in range(len(props))}
        all_states = set(range(n))
        subformulas = []

        def pre(z):
            out = set()
            for s in z:
                out.update(pred[s])
            return out

        def evaluate(node):
            kind = node[0]
            if kind == "true":
                result = set(all_states)
            elif kind == "false":
                result = set()
            elif kind == "prop":
                if node[1] not in prop_sets:
                    raise EvalError(
                        f"ctlcheck: گزارهٔ {node[1]} شناخته نیست؛ "
                        "گزاره‌ها: " + " و ".join(props))
                result = set(prop_sets[node[1]])
            elif kind == "not":
                result = all_states - evaluate(node[1])
            elif kind == "and":
                result = evaluate(node[1]) & evaluate(node[2])
            elif kind == "or":
                result = evaluate(node[1]) | evaluate(node[2])
            elif kind == "implies":
                result = (all_states - evaluate(node[1])) \
                    | evaluate(node[2])
            elif kind == "EX":
                result = pre(evaluate(node[1]))
            elif kind == "AX":
                result = all_states - pre(
                    all_states - evaluate(node[1]))
            elif kind in ("EF", "AF", "EG", "AG"):
                inner = evaluate(node[1])
                if kind == "EF":
                    result = fixpoint_until(all_states, inner)
                elif kind == "AF":
                    result = fixpoint_au(all_states, inner)
                elif kind == "EG":
                    result = fixpoint_eg(inner)
                else:
                    result = all_states - fixpoint_until(
                        all_states, all_states - inner)
            elif kind == "EU":
                result = fixpoint_until(
                    evaluate(node[1]), evaluate(node[2]))
            elif kind == "AU":
                result = fixpoint_au(
                    evaluate(node[1]), evaluate(node[2]))
            elif kind == "ER":
                f, g = evaluate(node[1]), evaluate(node[2])
                result = set(g)
                while True:
                    new = g & (f | pre(result))
                    if new == result:
                        break
                    result = new
            elif kind == "AR":
                f, g = evaluate(node[1]), evaluate(node[2])
                result = set(g)
                while True:
                    ax = all_states - pre(all_states - result)
                    new = g & (f | ax)
                    if new == result:
                        break
                    result = new
            else:
                raise EvalError("ctlcheck: گرهٔ داخلی ناشناخته")
            subformulas.append((_render(node), len(result)))
            return result

        def fixpoint_until(f, g):
            result = set(g)
            while True:
                new = g | (f & pre(result))
                if new == result:
                    return result
                result = new

        def fixpoint_au(f, g):
            result = set(g)
            while True:
                ax = all_states - pre(all_states - result)
                new = g | (f & ax)
                if new == result:
                    return result
                result = new

        def fixpoint_eg(f):
            result = set(f)
            while True:
                new = f & pre(result)
                if new == result:
                    return result
                result = new

        sat_set = evaluate(tree)

        def bfs_path(start, allowed, goals):
            if start in goals:
                return [start]
            parent = {start: None}
            queue = deque([start])
            while queue:
                s = queue.popleft()
                for t in succ[s]:
                    if t in parent or t not in allowed:
                        continue
                    parent[t] = s
                    if t in goals:
                        path = [t]
                        while parent[path[-1]] is not None:
                            path.append(parent[path[-1]])
                        return path[::-1]
                    queue.append(t)
            return []

        def lasso(start, allowed):
            """Path from start into a cycle inside allowed, with
            the cycle entry repeated at the end."""
            parent = {start: None}
            order = [start]
            stack = [start]
            on_stack = {start}
            iterators = {start: iter(succ[start])}
            while stack:
                s = stack[-1]
                advanced = False
                for t in iterators[s]:
                    if t not in allowed:
                        continue
                    if t in on_stack:
                        path = []
                        cur = s
                        while cur is not None:
                            path.append(cur)
                            cur = parent[cur]
                        return path[::-1] + [t]
                    if t not in parent:
                        parent[t] = s
                        stack.append(t)
                        on_stack.add(t)
                        iterators[t] = iter(succ[t])
                        advanced = True
                        break
                if not advanced:
                    stack.pop()
                    on_stack.discard(s)
            return []

        witness = []
        witness_kind = "none"
        n_sub = len(subformulas)
        if init is not None:
            kind = tree[0]
            if kind in ("EF", "EU") and init in sat_set:
                if kind == "EF":
                    allowed, goals = all_states, \
                        evaluate(tree[1])
                else:
                    allowed = evaluate(tree[1]) | \
                        evaluate(tree[2])
                    goals = evaluate(tree[2])
                witness = bfs_path(init, allowed, goals)
                witness_kind = "witness" if witness else "none"
            elif kind == "AG" and init not in sat_set:
                goals = all_states - evaluate(tree[1])
                witness = bfs_path(init, all_states, goals)
                witness_kind = \
                    "counterexample" if witness else "none"
            elif kind == "EG" and init in sat_set:
                witness = lasso(init, evaluate(tree[1]))
                witness_kind = "witness" if witness else "none"
            elif kind == "AF" and init not in sat_set:
                witness = lasso(
                    init, all_states - evaluate(tree[1]))
                witness_kind = \
                    "counterexample" if witness else "none"

        del subformulas[n_sub:]   # witness re-evaluations
        sat_col = np.zeros((n, 1), dtype=bool)
        for s in sat_set:
            sat_col[s, 0] = True
        fields = ["nStates", "satCount", "subformulas",
                  "subCounts", "witnessPath", "witnessKind"]
        row = {
            "nStates": num(n),
            "satCount": num(len(sat_set)),
            "subformulas": CellArray(
                [[text for text, _ in subformulas]]),
            "subCounts": np.array(
                [[float(c) for _, c in subformulas]]),
            "witnessPath": np.array(
                [[float(s + 1) for s in witness]]),
            "witnessKind": witness_kind,
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [sat_col, info])

    help_text = (
        "[sat, info] = ctlcheck(trans, labels, formula, "
        "'Props', {...}, 'Init', s)\n"
        "وارسی مدل CTL روی ساختار کریپکهٔ متناهی: trans ماتریس "
        "مجاورت است و هر حالت جانشین می‌خواهد، labels(i,j) درستی "
        "گزارهٔ اتمی j در حالت i است (نام‌ها p1 و p2 و مانند آن یا "
        "گزینهٔ Props). زبان فرمول ~ و & و | و -> و عملگرهای EX و AX "
        "و EF و AF و EG و AG و E[f U g] و A[f U g] و E[f R g] و "
        "A[f R g] دارد و با مشخصه‌های نقطهٔ ثابت کمینه و بیشینهٔ "
        "استاندارد ارزیابی می‌شود. sat ستون منطقی حالت‌های ارضاکننده "
        "است و با Init مسیر شاهد (EF و EU)، مسیر مثال نقض (AG) یا "
        "کمند چرخه‌ای (EG و AF) در info برمی‌گردد؛ شمار حالت‌های هر "
        "زیرفرمول نیز گزارش می‌شود.\n"
        "مثال: [sat, info] = ctlcheck([0 1 0; 0 0 1; 0 0 1], "
        "[0; 0; 1], 'AG (EF p1)', 'Init', 1)")
    return {"ctlcheck": (ctlcheck, help_text, (-1, 2),
                         "آزمون و راستی‌آزمایی")}
