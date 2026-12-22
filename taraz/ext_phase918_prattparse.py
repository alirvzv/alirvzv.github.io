"""Phase 918: Pratt (precedence-climbing) parser (prattparse).

Binding powers: ?: (right, 10) < comparisons (20) < + - (30)
< * / % (40) < unary - (50) < ^ (right, 60) < postfix ! (70).
So -2^2 = -(2^2) = -4 and 2^3^2 = 2^(3^2) = 512.  Comparisons
yield 1/0.  The S-expression tree and postfix form expose the
parse; unknown tokens and trailing garbage are explicit errors.
"""
import math
import re

_TOKEN_RE = re.compile(
    r"\s*(?:(\d+(?:\.\d*)?|\.\d+)|(<=|>=|==|!=|[-+*/%^!()?:<>]))")


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    # op -> (left binding power, right binding power)
    INFIX = {
        "?": (10, 9), "<": (20, 21), ">": (20, 21),
        "<=": (20, 21), ">=": (20, 21), "==": (20, 21),
        "!=": (20, 21), "+": (30, 31), "-": (30, 31),
        "*": (40, 41), "/": (40, 41), "%": (40, 41),
        "^": (60, 59),
    }

    def prattparse(it, a):
        if len(a) != 1:
            raise EvalError(
                "prattparse یک ورودی می‌خواهد: "
                "[value, info] = prattparse(text)")
        src = H["text_of"](a[0])
        if src is None:
            raise EvalError("prattparse: text رشته است")
        if len(src) > 10000:
            raise EvalError("prattparse: متن بیش از اندازه است")
        tokens = []
        pos = 0
        while pos < len(src):
            if src[pos] in " \t":
                pos += 1
                continue
            m = _TOKEN_RE.match(src, pos)
            if m is None or m.end() == pos:
                raise EvalError(
                    f"prattparse: نشانهٔ ناشناخته در جایگاه {pos + 1}")
            if m.group(1) is not None:
                tokens.append(("num", float(m.group(1))))
            else:
                tokens.append(("op", m.group(2)))
            pos = m.end()
        if not tokens:
            raise EvalError("prattparse: عبارت تهی است")
        if len(tokens) > 2000:
            raise EvalError("prattparse: نشانه‌ها بیش از اندازه‌اند")
        idx = [0]
        depth = [0]

        def peek():
            return tokens[idx[0]] if idx[0] < len(tokens) else (None, None)

        def advance():
            tok = peek()
            idx[0] += 1
            return tok

        def expect(op):
            if peek() != ("op", op):
                raise EvalError(f"prattparse: «{op}» انتظار می‌رفت")
            advance()

        def parse_expr(min_bp):
            depth[0] += 1
            if depth[0] > 400:
                depth[0] -= 1
                raise EvalError(
                    "prattparse: تودرتویی عبارت بیش از اندازه است")
            try:
                kind, val = advance()
                if kind == "num":
                    lhs = ("num", val)
                elif (kind, val) == ("op", "-"):
                    lhs = ("neg", parse_expr(50))
                elif (kind, val) == ("op", "+"):
                    lhs = parse_expr(50)
                elif (kind, val) == ("op", "("):
                    lhs = parse_expr(0)
                    expect(")")
                else:
                    raise EvalError(
                        "prattparse: آغاز عبارت نامعتبر است"
                        + (f": «{val}»" if val else " (پایان متن)"))
                while True:
                    kind, op = peek()
                    if (kind, op) == ("op", "!"):
                        if 70 < min_bp:
                            break
                        advance()
                        lhs = ("fact", lhs)
                        continue
                    if kind != "op" or op not in INFIX:
                        break
                    lbp, rbp = INFIX[op]
                    if lbp < min_bp:
                        break
                    advance()
                    if op == "?":
                        then = parse_expr(0)
                        expect(":")
                        other = parse_expr(rbp)
                        lhs = ("?:", lhs, then, other)
                    else:
                        rhs = parse_expr(rbp)
                        lhs = (op, lhs, rhs)
                return lhs
            finally:
                depth[0] -= 1

        node = parse_expr(0)
        if idx[0] != len(tokens):
            raise EvalError(
                "prattparse: پس از عبارت کامل نشانهٔ اضافی مانده است")

        def evaluate(nd):
            tag = nd[0]
            if tag == "num":
                return nd[1]
            if tag == "neg":
                return -evaluate(nd[1])
            if tag == "fact":
                v = evaluate(nd[1])
                if v < 0 or v != int(v) or v > 170:
                    raise EvalError(
                        "prattparse: فاکتوریل فقط برای عدد صحیح "
                        "نامنفی تا ۱۷۰ تعریف شده است")
                return float(math.factorial(int(v)))
            if tag == "?:":
                return evaluate(nd[2]) if evaluate(nd[1]) != 0 \
                    else evaluate(nd[3])
            lv, rv = evaluate(nd[1]), evaluate(nd[2])
            if tag == "+":
                return lv + rv
            if tag == "-":
                return lv - rv
            if tag == "*":
                return lv * rv
            if tag in ("/", "%"):
                if rv == 0:
                    raise EvalError("prattparse: تقسیم بر صفر")
                return lv / rv if tag == "/" else lv % rv
            if tag == "^":
                try:
                    out = lv ** rv
                except (OverflowError, ZeroDivisionError):
                    raise EvalError("prattparse: توان از دامنه بیرون است")
                if isinstance(out, complex) or not math.isfinite(out):
                    raise EvalError("prattparse: توان حقیقی متناهی نیست")
                return out
            if tag == "<":
                return 1.0 if lv < rv else 0.0
            if tag == ">":
                return 1.0 if lv > rv else 0.0
            if tag == "<=":
                return 1.0 if lv <= rv else 0.0
            if tag == ">=":
                return 1.0 if lv >= rv else 0.0
            if tag == "==":
                return 1.0 if lv == rv else 0.0
            return 1.0 if lv != rv else 0.0

        def fmt(v):
            return str(int(v)) if v == int(v) else repr(v)

        def sexpr(nd):
            if nd[0] == "num":
                return fmt(nd[1])
            if nd[0] in ("neg", "fact"):
                return f"({nd[0]} {sexpr(nd[1])})"
            if nd[0] == "?:":
                return (f"(?: {sexpr(nd[1])} {sexpr(nd[2])} "
                        f"{sexpr(nd[3])})")
            return f"({nd[0]} {sexpr(nd[1])} {sexpr(nd[2])})"

        def postfix(nd, out):
            if nd[0] == "num":
                out.append(fmt(nd[1]))
            elif nd[0] in ("neg", "fact"):
                postfix(nd[1], out)
                out.append(nd[0])
            elif nd[0] == "?:":
                postfix(nd[1], out)
                postfix(nd[2], out)
                postfix(nd[3], out)
                out.append("?:")
            else:
                postfix(nd[1], out)
                postfix(nd[2], out)
                out.append(nd[0])
            return out

        value = evaluate(node)
        fields = ["value", "tree", "postfix", "nTokens"]
        row = {
            "value": num(value),
            "tree": sexpr(node),
            "postfix": " ".join(postfix(node, [])),
            "nTokens": num(len(tokens)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(value), info])

    return {
        "prattparse": (
            prattparse,
            "[value, info] = prattparse(text)\n"
            "تجزیه‌گر پرت (صعود تقدم): عملگر شرطی ?: راست‌شرکت‌پذیر، "
            "مقایسه‌ها (خروجی ۱ یا ۰)، + و -، * و / و %، منفی یکانی، "
            "توان ^ راست‌شرکت‌پذیر و فاکتوریل پسوندی ! با قدرت "
            "بستن صریح؛ پس ‎-2^2‎ برابر ‎-(2^2)‎ و ‎2^3^2‎ برابر "
            "‎2^(3^2)‎ است. مقدار، درخت S-عبارتی و صورت پسوندی "
            "برمی‌گردد تا خود تجزیه دیده شود.\n"
            "مثال: [value, info] = prattparse('2+3*4^2')",
            (1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
