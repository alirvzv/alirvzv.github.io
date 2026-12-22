"""Phase 928: Thompson NFA regex engine (thompsonregex).

The pattern compiles to a Thompson NFA (literals, '.', classes
[a-z] and [^...], escapes \\d \\w \\s \\D \\W \\S and escaped
literals, '*', '+', '?', '|', groups and (?:...)) and is
simulated with epsilon closures over state sets, so matching
is O(states x text) with no backtracking blowup on patterns
like (a*)*b.  Full-match semantics; info also reports the
longest accepted prefix length (-1 when no prefix, not even
the empty one, is accepted), the state/transition counts and
the simulated closure work.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def thompsonregex(it, a):
        if len(a) != 2:
            raise EvalError(
                "thompsonregex دو ورودی می‌خواهد: [matched, info] = "
                "thompsonregex(pattern, text)")
        pattern = H["text_of"](a[0])
        text = H["text_of"](a[1])
        if pattern is None or text is None:
            raise EvalError("thompsonregex: pattern و text رشته‌اند")
        if len(pattern) > 1000 or len(text) > 100000:
            raise EvalError("thompsonregex: ورودی بیش از اندازه است")
        pos = [0]
        depth = [0]

        def peek():
            return pattern[pos[0]] if pos[0] < len(pattern) else ""

        def advance():
            ch = peek()
            pos[0] += 1
            return ch

        # AST: ('eps',) ('pred', kind, data) ('cat', x, y)
        #      ('alt', x, y) ('star', x) ('plus', x) ('opt', x)
        def parse_alt():
            depth[0] += 1
            if depth[0] > 200:
                depth[0] -= 1
                raise EvalError(
                    "thompsonregex: تودرتویی الگو بیش از اندازه است")
            try:
                node = parse_cat()
                while peek() == "|":
                    advance()
                    node = ("alt", node, parse_cat())
                return node
            finally:
                depth[0] -= 1

        def parse_cat():
            node = ("eps",)
            while peek() not in ("", "|", ")"):
                node = ("cat", node, parse_repeat())
            return node

        def parse_repeat():
            node = parse_atom()
            while peek() in ("*", "+", "?"):
                op = advance()
                node = ({"*": "star", "+": "plus", "?": "opt"}[op],
                        node)
            return node

        def parse_class():
            advance()  # '['
            negated = False
            if peek() == "^":
                negated = True
                advance()
            chars = set()
            first = True
            while True:
                if pos[0] >= len(pattern):
                    raise EvalError(
                        "thompsonregex: کلاس نویسه ناتمام است")
                if peek() == "]" and not first:
                    advance()
                    break
                first = False
                lo = advance()
                if lo == "\\":
                    if pos[0] >= len(pattern):
                        raise EvalError(
                            "thompsonregex: گریز ناتمام در کلاس است")
                    lo = advance()
                if peek() == "-" and pos[0] + 1 < len(pattern) \
                        and pattern[pos[0] + 1] != "]":
                    advance()
                    hi = advance()
                    if hi == "\\":
                        hi = advance()
                    if ord(hi) < ord(lo):
                        raise EvalError(
                            "thompsonregex: بازهٔ کلاس وارونه است")
                    if ord(hi) - ord(lo) > 10000:
                        raise EvalError(
                            "thompsonregex: بازهٔ کلاس بیش از اندازه است")
                    for code in range(ord(lo), ord(hi) + 1):
                        chars.add(chr(code))
                else:
                    chars.add(lo)
            if not chars and not negated:
                raise EvalError("thompsonregex: کلاس نویسه تهی است")
            return ("pred", "class", (frozenset(chars), negated))

        def parse_atom():
            ch = peek()
            if ch == "(":
                advance()
                if pattern[pos[0]:pos[0] + 2] == "?:":
                    pos[0] += 2
                node = parse_alt()
                if peek() != ")":
                    raise EvalError(
                        "thompsonregex: پرانتز بسته انتظار می‌رفت")
                advance()
                return node
            if ch == "[":
                return parse_class()
            if ch == ".":
                advance()
                return ("pred", "any", None)
            if ch == "\\":
                advance()
                if pos[0] >= len(pattern):
                    raise EvalError(
                        "thompsonregex: گریز در پایان الگو ناتمام است")
                esc = advance()
                if esc in "dwsDWS":
                    return ("pred", esc, None)
                return ("pred", "char", esc)
            if ch in ("*", "+", "?", "|", ")"):
                raise EvalError(
                    f"thompsonregex: «{ch}» بی‌عملوند آمده است")
            advance()
            return ("pred", "char", ch)

        ast = parse_alt()
        if pos[0] != len(pattern):
            raise EvalError(
                "thompsonregex: پس از الگو نویسهٔ اضافی مانده است")

        # ---- Thompson construction ----
        # transitions[state] = [(predicate or None, target)]
        transitions = []

        def new_state():
            transitions.append([])
            if len(transitions) > 10000:
                raise EvalError(
                    "thompsonregex: حالت‌های NFA بیش از اندازه‌اند")
            return len(transitions) - 1

        def build(node):
            """Return (start, accept) fragment."""
            tag = node[0]
            if tag == "eps":
                s, t = new_state(), new_state()
                transitions[s].append((None, t))
                return s, t
            if tag == "pred":
                s, t = new_state(), new_state()
                transitions[s].append(((node[1], node[2]), t))
                return s, t
            if tag == "cat":
                s1, t1 = build(node[1])
                s2, t2 = build(node[2])
                transitions[t1].append((None, s2))
                return s1, t2
            if tag == "alt":
                s, t = new_state(), new_state()
                s1, t1 = build(node[1])
                s2, t2 = build(node[2])
                transitions[s].append((None, s1))
                transitions[s].append((None, s2))
                transitions[t1].append((None, t))
                transitions[t2].append((None, t))
                return s, t
            if tag == "star":
                s, t = new_state(), new_state()
                s1, t1 = build(node[1])
                transitions[s].append((None, s1))
                transitions[s].append((None, t))
                transitions[t1].append((None, s1))
                transitions[t1].append((None, t))
                return s, t
            if tag == "plus":
                s1, t1 = build(node[1])
                t = new_state()
                transitions[t1].append((None, s1))
                transitions[t1].append((None, t))
                return s1, t
            # opt
            s, t = new_state(), new_state()
            s1, t1 = build(node[1])
            transitions[s].append((None, s1))
            transitions[s].append((None, t))
            transitions[t1].append((None, t))
            return s, t

        start, accept = build(ast)

        def matches(pred, ch):
            kind, data = pred
            if kind == "char":
                return ch == data
            if kind == "any":
                return ch != "\n"
            if kind == "class":
                chars, negated = data
                return (ch in chars) != negated
            if kind == "d":
                return ch.isdigit()
            if kind == "D":
                return not ch.isdigit()
            if kind == "w":
                return ch.isalnum() or ch == "_"
            if kind == "W":
                return not (ch.isalnum() or ch == "_")
            if kind == "s":
                return ch in " \t\r\n"
            return ch not in " \t\r\n"

        work = [0]

        def closure(states):
            seen = set(states)
            stack = list(states)
            while stack:
                u = stack.pop()
                work[0] += 1
                for pred, v in transitions[u]:
                    if pred is None and v not in seen:
                        seen.add(v)
                        stack.append(v)
            return seen

        current = closure({start})
        longest = 0 if accept in current else -1
        for i, ch in enumerate(text):
            nxt = set()
            for u in current:
                work[0] += 1
                for pred, v in transitions[u]:
                    if pred is not None and matches(pred, ch):
                        nxt.add(v)
            current = closure(nxt)
            if accept in current:
                longest = i + 1
            if not current:
                # Dead: remaining prefixes cannot accept, but the
                # longest prefix is already settled.
                break
        matched = 1.0 if accept in current and longest == len(text) \
            else 0.0
        fields = ["matched", "longestPrefix", "nStates",
                  "nTransitions", "work", "textLength"]
        row = {
            "matched": num(matched),
            "longestPrefix": num(longest),
            "nStates": num(len(transitions)),
            "nTransitions": num(sum(len(t) for t in transitions)),
            "work": num(work[0]),
            "textLength": num(len(text)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(matched), info])

    return {
        "thompsonregex": (
            thompsonregex,
            "[matched, info] = thompsonregex(pattern, text)\n"
            "موتور عبارت منظم تامپسون: الگو (نویسه، نقطه، کلاس "
            "‎[a-z]‎ و نقیضش، گریزهای ‎\\d \\w \\s‎، ستاره و به‌علاوه "
            "و پرسش، گزینش و گروه) به NFA تامپسون کامپایل و با "
            "بستار اپسیلون روی مجموعهٔ حالت‌ها شبیه‌سازی می‌شود؛ "
            "پس زمان خطی در اندازهٔ متن است و الگوی فاجعه‌بار "
            "‎(a*)*b‎ هم پس‌گردی نمایی ندارد. انطباق کامل متن و "
            "بلندترین پیشوند پذیرفته‌شده (‎-1‎ اگر هیچ پیشوندی) و "
            "شمار حالت‌ها برمی‌گردد.\n"
            "مثال: [matched, info] = thompsonregex('(a|b)*abb', "
            "'ababb')",
            (2, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
