"""Phase 514: fault tree with minimal cut sets (faulttree).

Boolean expression over basic events with &, |, ~ and parentheses
(and/or/not also accepted).  Top-event probability and Birnbaum /
Fussell-Vesely importance are exact by Shannon decomposition with
memoisation, so repeated events are handled correctly.  Minimal
cut sets come from MOCUS expansion for coherent (NOT-free) trees.
"""
import math
import re


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def faulttree(it, a):
        if len(a) != 2:
            raise EvalError(
                "faulttree دو ورودی می‌خواهد: "
                "[P, cuts, table, summary] = faulttree(expr, p)")
        expr = H["text_of"](a[0])
        if expr is None or not expr.strip():
            raise EvalError(
                "faulttree: expr رشتهٔ بولی مانند 'A & (B | C)' است")
        p_mat = H["as_array"](a[1])
        if isinstance(p_mat, str):
            raise EvalError("faulttree: p باید عددی باشد")
        p_mat = np.asarray(p_mat)
        if np.iscomplexobj(p_mat) or p_mat.ndim != 2 \
                or min(p_mat.shape) != 1 or p_mat.size == 0:
            raise EvalError("faulttree: p بردار احتمال رویدادهای پایه است")
        p = np.asarray(p_mat, dtype=float).ravel()
        if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
            raise EvalError("faulttree: احتمال‌های p میان 0 و 1‌اند")

        tokens = re.findall(r"[A-Za-z][A-Za-z0-9_]*|[&|~()]", expr)
        if "".join(tokens).replace(" ", "") != expr.replace(" ", ""):
            raise EvalError(
                "faulttree: در expr فقط نام رویداد و & و | و ~ و "
                "پرانتز مجاز است")
        names = []
        pos = 0

        def peek():
            return tokens[pos] if pos < len(tokens) else None

        def parse_or():
            nonlocal pos
            node = parse_and()
            parts = [node]
            while peek() in ("|", "or"):
                pos += 1
                parts.append(parse_and())
            return parts[0] if len(parts) == 1 else ("or", tuple(parts))

        def parse_and():
            nonlocal pos
            node = parse_unary()
            parts = [node]
            while peek() in ("&", "and"):
                pos += 1
                parts.append(parse_unary())
            return parts[0] if len(parts) == 1 else ("and", tuple(parts))

        def parse_unary():
            nonlocal pos
            tok = peek()
            if tok in ("~", "not"):
                pos += 1
                return ("not", parse_unary())
            if tok == "(":
                pos += 1
                node = parse_or()
                if peek() != ")":
                    raise EvalError("faulttree: پرانتز بسته گم شده است")
                pos += 1
                return node
            if tok is None or tok in ("&", "|", ")", "and", "or"):
                raise EvalError(
                    "faulttree: عبارت بولی ناقص یا نادرست است")
            pos += 1
            if tok not in names:
                names.append(tok)
            return ("var", names.index(tok))

        tree = parse_or()
        if pos != len(tokens):
            raise EvalError("faulttree: عبارت بولی اضافی در انتها مانده است")
        n = len(names)
        if n > 24:
            raise EvalError("faulttree: شمار رویداد پایه حداکثر 24 است")
        if p.size != n:
            raise EvalError(
                f"faulttree: p باید {n} عضو داشته باشد، به ترتیب "
                "نخستین ظهور رویدادها در expr: " + ", ".join(names))

        def simplify(node, var, val):
            kind = node[0]
            if kind == "var":
                return val if node[1] == var else node
            if kind == "not":
                inner = simplify(node[1], var, val)
                return (not inner) if isinstance(inner, bool) \
                    else ("not", inner)
            parts = [simplify(c, var, val) for c in node[1]]
            if kind == "and":
                if any(c is False for c in parts):
                    return False
                parts = [c for c in parts if c is not True]
                if not parts:
                    return True
            else:
                if any(c is True for c in parts):
                    return True
                parts = [c for c in parts if c is not False]
                if not parts:
                    return False
            if len(parts) == 1:
                return parts[0]
            return (kind, tuple(sorted(parts, key=repr)))

        def first_var(node):
            if node[0] == "var":
                return node[1]
            if node[0] == "not":
                return first_var(node[1])
            return min(first_var(c) for c in node[1])

        memo = {}

        def prob(node):
            if isinstance(node, bool):
                return 1.0 if node else 0.0
            if node in memo:
                return memo[node]
            var = first_var(node)
            val = p[var] * prob(simplify(node, var, True)) \
                + (1.0 - p[var]) * prob(simplify(node, var, False))
            memo[node] = val
            return val

        top = prob(tree)
        birnbaum = np.empty(n)
        fv = np.empty(n)
        for i in range(n):
            p_up = prob(simplify(tree, i, True))
            p_down = prob(simplify(tree, i, False))
            birnbaum[i] = p_up - p_down
            fv[i] = (top - p_down) / top if top > 0 else 0.0
        criticality = birnbaum * p / top if top > 0 else np.zeros(n)
        table = np.column_stack([
            np.arange(1, n + 1, dtype=float), p, birnbaum, fv,
            criticality])

        def has_not(node):
            if node[0] == "not":
                return True
            if node[0] == "var":
                return False
            return any(has_not(c) for c in node[1])

        coherent = not has_not(tree)
        cut_sets = []
        if coherent:
            def expand(node):
                if node[0] == "var":
                    return [frozenset((node[1],))]
                if node[0] == "or":
                    out = []
                    for c in node[1]:
                        out.extend(expand(c))
                        if len(out) > 20000:
                            raise EvalError(
                                "faulttree: شمار برش‌ها از 20000 "
                                "گذشت")
                    return out
                out = [frozenset()]
                for c in node[1]:
                    child = expand(c)
                    out = [s | t for s in out for t in child]
                    if len(out) > 20000:
                        raise EvalError(
                            "faulttree: شمار برش‌ها از 20000 گذشت")
                return out

            raw = list(dict.fromkeys(expand(tree)))
            cut_sets = [s for s in raw
                        if not any(t < s for t in raw)]
            cut_sets.sort(key=lambda s: (len(s), sorted(s)))
        if cut_sets:
            width = max(len(s) for s in cut_sets)
            cuts = np.zeros((len(cut_sets), width))
            for i, s in enumerate(cut_sets):
                members = sorted(v + 1 for v in s)
                cuts[i, :len(members)] = members
        else:
            cuts = np.zeros((0, 0))
        fields = ["topProb", "numBasic", "numCutSets", "coherent",
                  "mostImportant"]
        summary = H["StructArray"](fields, [[{
            "topProb": np.array([[top]]),
            "numBasic": np.array([[float(n)]]),
            "numCutSets": np.array([[float(len(cut_sets))]]),
            "coherent": H["logical_scalar"](coherent),
            "mostImportant": np.array(
                [[float(np.argmax(birnbaum) + 1)]]),
        }]])
        return H["multi_out"](it, [np.array([[top]]), cuts, table,
                                   summary])

    help_text = (
        "[P, cuts, table, summary] = faulttree(expr, p)\n"
        "درخت خطا از عبارت بولی رویدادهای پایه با & و | و ~ و پرانتز "
        "(and و or و not هم پذیرفته است)؛ p احتمال خرابی هر رویداد به "
        "ترتیب نخستین ظهور در expr است. P احتمال دقیق رویداد رأس با "
        "تجزیهٔ شانون و حافظه‌دار است، پس رویداد تکراری درست حساب "
        "می‌شود. cuts برش‌های کمینهٔ درخت همدوس (بی ~) با روش MOCUS "
        "است، هر سطر یک برش با شمارهٔ رویدادها و صفر برای جای خالی؛ "
        "table ستون‌های [رویداد، p، اهمیت بیرنباوم، فاسل-وسلی، "
        "بحرانی] را دارد.\n"
        "مثال: [P, cuts] = faulttree('A & (B | C)', [0.1 0.2 0.3])")
    return {"faulttree": (faulttree, help_text, (-1, 4),
                          "جعبه‌ابزار مهندسی صنایع")}
