"""Phase 917: parser combinators (parsercomb).

An arithmetic-expression parser assembled from combinators --
seq, alt, many, opt, mapv, token -- instead of hand-written
recursive descent.  Grammar: expr := term (('+'|'-') term)*,
term := factor (('*'|'/'|'%') factor)*,
factor := '-' factor | atom, atom := number | '(' expr ')'.
The value, the postfix (RPN) form and the node count come back;
trailing garbage and division by zero are explicit errors.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def parsercomb(it, a):
        if len(a) != 1:
            raise EvalError(
                "parsercomb یک ورودی می‌خواهد: "
                "[value, info] = parsercomb(text)")
        src = H["text_of"](a[0])
        if src is None:
            raise EvalError("parsercomb: text رشته است")
        if len(src) > 10000:
            raise EvalError("parsercomb: متن بیش از اندازه است")
        s = src
        depth = [0]

        # A parser is fn(pos) -> (value, new_pos) or None.
        # value is an AST node: ('num', x) or (op, left, right)
        # or ('neg', child).
        def token(ch):
            def parse(pos):
                p = pos
                while p < len(s) and s[p] in " \t":
                    p += 1
                if p < len(s) and s[p] == ch:
                    return ch, p + 1
                return None
            return parse

        def seq(*parsers):
            def parse(pos):
                out, p = [], pos
                for parser in parsers:
                    got = parser(p)
                    if got is None:
                        return None
                    out.append(got[0])
                    p = got[1]
                return out, p
            return parse

        def alt(*parsers):
            def parse(pos):
                for parser in parsers:
                    got = parser(pos)
                    if got is not None:
                        return got
                return None
            return parse

        def many(parser):
            def parse(pos):
                out, p = [], pos
                for _ in range(len(s) + 1):
                    got = parser(p)
                    if got is None:
                        return out, p
                    if got[1] == p:
                        return out, p
                    out.append(got[0])
                    p = got[1]
                return out, p
            return parse

        def mapv(parser, fn):
            def parse(pos):
                got = parser(pos)
                if got is None:
                    return None
                return fn(got[0]), got[1]
            return parse

        def number(pos):
            p = pos
            while p < len(s) and s[p] in " \t":
                p += 1
            start = p
            seen_dot = False
            while p < len(s) and (s[p].isdigit()
                                  or (s[p] == "." and not seen_dot)):
                if s[p] == ".":
                    seen_dot = True
                p += 1
            if p == start or s[start:p] == ".":
                return None
            return ("num", float(s[start:p])), p

        def fold(parts):
            node, rest = parts
            for op, rhs in rest:
                node = (op, node, rhs)
            return node

        def lazy(thunk):
            def parse(pos):
                depth[0] += 1
                if depth[0] > 400:
                    depth[0] -= 1
                    raise EvalError(
                        "parsercomb: تودرتویی عبارت بیش از اندازه است")
                try:
                    return thunk()(pos)
                finally:
                    depth[0] -= 1
            return parse

        expr = lazy(lambda: mapv(
            seq(term, many(seq(alt(token("+"), token("-")), term))),
            fold))
        term = lazy(lambda: mapv(
            seq(factor,
                many(seq(alt(token("*"), token("/"), token("%")),
                         factor))),
            fold))
        factor = lazy(lambda: alt(
            mapv(seq(token("-"), factor),
                 lambda parts: ("neg", parts[1])),
            atom))
        atom = lazy(lambda: alt(
            number,
            mapv(seq(token("("), expr, token(")")),
                 lambda parts: parts[1])))

        got = expr(0)
        if got is None:
            raise EvalError(
                "parsercomb: عبارت نامعتبر است؛ عدد، پرانتز و "
                "عملگرهای + - * / % پذیرفته‌اند")
        node, pos = got
        while pos < len(s) and s[pos] in " \t":
            pos += 1
        if pos != len(s):
            raise EvalError(
                f"parsercomb: پس از عبارت کامل، «{s[pos:]}» "
                f"در جایگاه {pos + 1} مانده است")

        def evaluate(nd):
            if nd[0] == "num":
                return nd[1]
            if nd[0] == "neg":
                return -evaluate(nd[1])
            op, left, right = nd
            lv, rv = evaluate(left), evaluate(right)
            if op == "+":
                return lv + rv
            if op == "-":
                return lv - rv
            if op == "*":
                return lv * rv
            if rv == 0:
                raise EvalError("parsercomb: تقسیم بر صفر")
            if op == "/":
                return lv / rv
            return lv % rv

        def postfix(nd, out):
            if nd[0] == "num":
                v = nd[1]
                out.append(str(int(v)) if v == int(v) else repr(v))
            elif nd[0] == "neg":
                postfix(nd[1], out)
                out.append("neg")
            else:
                postfix(nd[1], out)
                postfix(nd[2], out)
                out.append(nd[0])
            return out

        def count(nd):
            if nd[0] == "num":
                return 1
            if nd[0] == "neg":
                return 1 + count(nd[1])
            return 1 + count(nd[1]) + count(nd[2])

        def sexpr(nd):
            if nd[0] == "num":
                v = nd[1]
                return str(int(v)) if v == int(v) else repr(v)
            if nd[0] == "neg":
                return f"(neg {sexpr(nd[1])})"
            return f"({nd[0]} {sexpr(nd[1])} {sexpr(nd[2])})"

        value = evaluate(node)
        fields = ["value", "postfix", "tree", "nNodes", "consumed"]
        row = {
            "value": num(value),
            "postfix": " ".join(postfix(node, [])),
            "tree": sexpr(node),
            "nNodes": num(count(node)),
            "consumed": num(pos),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(value), info])

    return {
        "parsercomb": (
            parsercomb,
            "[value, info] = parsercomb(text)\n"
            "تجزیه با ترکیب‌گرها (seq و alt و many و mapv) به جای "
            "نزول بازگشتی دستی: عبارت حسابی با + و - و * و / و % و "
            "منفی یکانی و پرانتز تجزیه و ارزیابی می‌شود؛ تقدم "
            "ضرب‌مانندها بالاتر و هر دو سطح چپ‌شرکت‌پذیرند. مقدار، "
            "صورت پسوندی (RPN)، درخت S-عبارتی و شمار گره‌ها "
            "برمی‌گردد؛ ماندهٔ اضافی و تقسیم بر صفر خطای صریح‌اند.\n"
            "مثال: [value, info] = parsercomb('2*(3+4)-5')",
            (1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
