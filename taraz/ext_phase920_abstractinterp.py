"""Phase 920: abstract interpretation, interval domain
(abstractinterp).

Program text: assignments 'x = expr', 'while cond; ...; end' and
'if cond; ...; else; ...; end' separated by ';'.  Expressions use
+ - * and unary minus over integer constants and variables;
conditions are expr < expr, <=, >, >=, ==, !=.  Each variable is
an interval [lo, hi] (possibly infinite); loop heads iterate to a
fixpoint with delayed widening: after widenAfter ascending joins
(default 25) a still-growing bound jumps to infinity, which is
what guarantees termination on unbounded loops.  An unreachable
exit is reported as bottom (lo > hi) with reachable = 0.
"""
import math
import re

_TOKEN_RE = re.compile(
    r"\s*(?:(\d+)|([A-Za-z_][A-Za-z0-9_]*)|(<=|>=|==|!=|[-+*<>=();]))")
INF = math.inf


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def abstractinterp(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "abstractinterp یک یا دو ورودی می‌خواهد: "
                "[info, intervals] = abstractinterp(program, widenAfter)")
        src = H["text_of"](a[0])
        if src is None:
            raise EvalError("abstractinterp: program رشته است")
        if len(src) > 10000:
            raise EvalError("abstractinterp: متن بیش از اندازه است")
        widen_after = 25
        if len(a) == 2:
            arr = H["as_array"](a[1])
            if arr.size != 1 or float(arr.ravel()[0]) != int(
                    float(arr.ravel()[0])):
                raise EvalError(
                    "abstractinterp: widenAfter عدد صحیح است")
            widen_after = int(float(arr.ravel()[0]))
            if not 0 <= widen_after <= 10000:
                raise EvalError(
                    "abstractinterp: widenAfter میان ۰ و ۱۰۰۰۰ است")
        tokens = []
        pos = 0
        while pos < len(src):
            if src[pos] in " \t\r\n":
                pos += 1
                continue
            m = _TOKEN_RE.match(src, pos)
            if m is None:
                raise EvalError(
                    "abstractinterp: نشانهٔ ناشناخته در جایگاه "
                    f"{pos + 1}")
            if m.group(1) is not None:
                tokens.append(("int", int(m.group(1))))
            elif m.group(2) is not None:
                word = m.group(2)
                tokens.append((word if word in
                               ("while", "if", "else", "end") else "id",
                               word))
            else:
                tokens.append((m.group(3), m.group(3)))
            pos = m.end()
        idx = [0]
        depth = [0]

        def peek():
            return tokens[idx[0]] if idx[0] < len(tokens) else (None, None)

        def advance():
            tok = peek()
            idx[0] += 1
            return tok

        def expect(kind):
            if peek()[0] != kind:
                raise EvalError(
                    f"abstractinterp: «{kind}» انتظار می‌رفت")
            advance()

        def parse_block(stoppers):
            stmts = []
            while peek()[0] not in stoppers and peek()[0] is not None:
                if peek()[0] == ";":
                    advance()
                    continue
                stmts.append(parse_stmt())
                if peek()[0] == ";":
                    advance()
            return stmts

        def parse_stmt():
            depth[0] += 1
            if depth[0] > 100:
                depth[0] -= 1
                raise EvalError(
                    "abstractinterp: تودرتویی برنامه بیش از اندازه است")
            try:
                kind = peek()[0]
                if kind == "while":
                    advance()
                    cond = parse_cond()
                    expect(";")
                    body = parse_block({"end"})
                    expect("end")
                    return ("while", cond, body)
                if kind == "if":
                    advance()
                    cond = parse_cond()
                    expect(";")
                    yes = parse_block({"else", "end"})
                    no = []
                    if peek()[0] == "else":
                        advance()
                        if peek()[0] == ";":
                            advance()
                        no = parse_block({"end"})
                    expect("end")
                    return ("if", cond, yes, no)
                if kind == "id":
                    name = advance()[1]
                    expect("=")
                    return ("assign", name, parse_expr())
                raise EvalError(
                    "abstractinterp: دستور نامعتبر است"
                    + (f": «{peek()[1]}»" if peek()[1] else ""))
            finally:
                depth[0] -= 1

        def parse_cond():
            left = parse_expr()
            if peek()[0] not in ("<", "<=", ">", ">=", "==", "!="):
                raise EvalError(
                    "abstractinterp: در شرط عملگر مقایسه لازم است")
            op = advance()[0]
            return (op, left, parse_expr())

        def parse_expr():
            node = parse_term()
            while peek()[0] in ("+", "-"):
                op = advance()[0]
                node = (op, node, parse_term())
            return node

        def parse_term():
            node = parse_atom()
            while peek()[0] == "*":
                advance()
                node = ("*", node, parse_atom())
            return node

        def parse_atom():
            kind, val = advance()
            if kind == "int":
                return ("int", float(val))
            if kind == "id":
                return ("var", val)
            if kind == "-":
                return ("neg", parse_atom())
            if kind == "(":
                node = parse_expr()
                expect(")")
                return node
            raise EvalError(
                "abstractinterp: آغاز عبارت نامعتبر است"
                + (f": «{val}»" if val else " (پایان متن)"))

        program = parse_block(set())
        if idx[0] != len(tokens):
            raise EvalError(
                "abstractinterp: پس از برنامه نشانهٔ اضافی مانده است")
        if not program:
            raise EvalError("abstractinterp: برنامه تهی است")

        # ---- interval domain; state: dict var -> (lo, hi) ----
        # Bottom is None.  Unassigned variables read as top.
        TOP = (-INF, INF)
        stats = {"iterations": 0, "widened": 0}

        def join(s1, s2):
            if s1 is None:
                return dict(s2) if s2 is not None else None
            if s2 is None:
                return dict(s1)
            out = {}
            for var in set(s1) | set(s2):
                a1 = s1.get(var, TOP)
                a2 = s2.get(var, TOP)
                out[var] = (min(a1[0], a2[0]), max(a1[1], a2[1]))
            return out

        def widen(old, new):
            out = {}
            changed = False
            for var in set(old) | set(new):
                o = old.get(var, TOP)
                n = new.get(var, TOP)
                lo = n[0] if n[0] >= o[0] else -INF
                hi = n[1] if n[1] <= o[1] else INF
                if (lo, hi) != n:
                    changed = True
                out[var] = (lo, hi)
            if changed:
                stats["widened"] += 1
            return out

        def same(s1, s2):
            if s1 is None or s2 is None:
                return s1 is s2
            keys = set(s1) | set(s2)
            return all(s1.get(k, TOP) == s2.get(k, TOP) for k in keys)

        def ev(state, node):
            tag = node[0]
            if tag == "int":
                return (node[1], node[1])
            if tag == "var":
                return state.get(node[1], TOP)
            if tag == "neg":
                lo, hi = ev(state, node[1])
                return (-hi, -lo)
            a1 = ev(state, node[1])
            a2 = ev(state, node[2])
            if tag == "+":
                return (a1[0] + a2[0], a1[1] + a2[1])
            if tag == "-":
                return (a1[0] - a2[1], a1[1] - a2[0])
            prods = []
            for x in a1:
                for y in a2:
                    if x == 0 or y == 0:
                        prods.append(0.0)
                    else:
                        prods.append(x * y)
            return (min(prods), max(prods))

        def refine(state, cond, truth):
            """State restricted to cond == truth, or None (bottom).
            Only a bare variable against an interval is refined;
            anything else keeps the state (sound over-approx)."""
            if state is None:
                return None
            op, left, right = cond
            flip = {"<": ">=", "<=": ">", ">": "<=", ">=": "<",
                    "==": "!=", "!=": "=="}
            if not truth:
                op = flip[op]
            var = None
            bound = None
            swapped = {"<": ">", "<=": ">=", ">": "<", ">=": "<=",
                       "==": "==", "!=": "!="}
            if left[0] == "var":
                var, bound = left[1], ev(state, right)
            elif right[0] == "var":
                var, bound = right[1], ev(state, left)
                op = swapped[op]
            if var is None:
                return dict(state)
            lo, hi = state.get(var, TOP)
            blo, bhi = bound
            if op == "<":
                hi = min(hi, bhi - 1) if bhi != INF else hi
                # integer domain: x < bhi means x <= bhi-1 only
                # when the bound is a point; interval bound uses
                # its top end conservatively minus epsilon-free:
                hi = min(state.get(var, TOP)[1],
                         bhi - 1 if bhi == blo and bhi != INF
                         else bhi)
            elif op == "<=":
                hi = min(hi, bhi)
            elif op == ">":
                lo = max(lo, blo + 1 if blo == bhi and blo != -INF
                         else blo)
            elif op == ">=":
                lo = max(lo, blo)
            elif op == "==":
                lo, hi = max(lo, blo), min(hi, bhi)
            else:  # != : only a point bound trims an endpoint
                if blo == bhi:
                    if lo == blo:
                        lo = blo + 1
                    if hi == blo:
                        hi = blo - 1
            if lo > hi:
                return None
            out = dict(state)
            out[var] = (lo, hi)
            return out

        def run_block(state, stmts):
            for stmt in stmts:
                if state is None:
                    return None
                state = run_stmt(state, stmt)
            return state

        def run_stmt(state, stmt):
            tag = stmt[0]
            if tag == "assign":
                out = dict(state)
                out[stmt[1]] = ev(state, stmt[2])
                return out
            if tag == "if":
                yes = run_block(refine(state, stmt[1], True), stmt[2])
                no = run_block(refine(state, stmt[1], False), stmt[3])
                return join(yes, no)
            # while: fixpoint at the loop head with widening
            head = dict(state)
            joins = 0
            for _ in range(100000):
                stats["iterations"] += 1
                body_out = run_block(refine(head, stmt[1], True),
                                     stmt[2])
                merged = join(head, body_out)
                if same(merged, head):
                    head = merged
                    break
                joins += 1
                if joins > widen_after:
                    merged = widen(head, merged)
                    if same(merged, head):
                        head = merged
                        break
                head = merged
            else:
                raise EvalError(
                    "abstractinterp: نقطهٔ ثابت به سقف تکرار رسید")
            return refine(head, stmt[1], False)

        final = run_block({}, program)
        reachable = final is not None
        variables = sorted(final) if reachable else []
        intervals = np.zeros((len(variables), 2))
        for i, var in enumerate(variables):
            intervals[i] = final[var]
        fields = ["vars", "intervals", "reachable", "iterations",
                  "widened", "widenAfter"]
        row = {
            "vars": CellArray([variables]) if variables
                    else CellArray([]),
            "intervals": intervals,
            "reachable": num(1 if reachable else 0),
            "iterations": num(stats["iterations"]),
            "widened": num(stats["widened"]),
            "widenAfter": num(widen_after),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [info, intervals])

    return {
        "abstractinterp": (
            abstractinterp,
            "[info, intervals] = abstractinterp(program, widenAfter)\n"
            "تفسیر انتزاعی در دامنهٔ بازه‌ای: برنامه با انتساب و "
            "while و if و end و شرط‌های مقایسه‌ای، روی بازهٔ "
            "‎[lo, hi]‎ هر متغیر اجرا می‌شود؛ سر حلقه تا نقطهٔ "
            "ثابت تکرار می‌شود و پس از widenAfter پیوند صعودی "
            "(پیش‌فرض ۲۵) کرانِ هنوزرشدکننده با پهن‌کردن "
            "(widening) به بی‌نهایت می‌پرد تا حلقهٔ بی‌کران هم "
            "بایستد. خروجی بازهٔ پایانی هر متغیر، دسترس‌پذیری "
            "پایان برنامه و شمار تکرار و پهن‌کردن است؛ متغیر "
            "خوانده‌شدهٔ بی‌انتساب بازهٔ کامل دارد.\n"
            "مثال: [info, intervals] = abstractinterp("
            "'x = 0; while x < 10; x = x + 1; end; y = x * 2')",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
