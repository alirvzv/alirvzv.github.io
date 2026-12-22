"""Phase 919: Hindley-Milner type inference (hindleymilner).

Algorithm W over a small lambda calculus: integer and boolean
literals, variables, fun x -> e, application by juxtaposition,
let x = e in e (with generalization), if c then a else b, and
the operators + - * (int -> int -> int), < (int -> int -> bool)
and == (forall a. a -> a -> bool).  The principal type is
returned with canonical variable names 'a, 'b, ... in order of
first appearance.  The occurs check rejects x x.
"""
import re

_TOKEN_RE = re.compile(
    r"\s*(?:(\d+)|([A-Za-z_][A-Za-z0-9_]*)|(->|==|[-+*<()=]))")
_KEYWORDS = {"fun", "let", "in", "if", "then", "else",
             "true", "false"}


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    # Types: ('int',) ('bool',) ('var', id) ('fun', a, b)
    def hindleymilner(it, a):
        if len(a) != 1:
            raise EvalError(
                "hindleymilner یک ورودی می‌خواهد: "
                "[type, info] = hindleymilner(text)")
        src = H["text_of"](a[0])
        if src is None:
            raise EvalError("hindleymilner: text رشته است")
        if len(src) > 10000:
            raise EvalError("hindleymilner: متن بیش از اندازه است")
        tokens = []
        pos = 0
        while pos < len(src):
            if src[pos] in " \t\r\n":
                pos += 1
                continue
            m = _TOKEN_RE.match(src, pos)
            if m is None:
                raise EvalError(
                    f"hindleymilner: نشانهٔ ناشناخته در جایگاه {pos + 1}")
            if m.group(1) is not None:
                tokens.append(("int", int(m.group(1))))
            elif m.group(2) is not None:
                word = m.group(2)
                tokens.append((word if word in _KEYWORDS else "id", word))
            else:
                tokens.append((m.group(3), m.group(3)))
            pos = m.end()
        if not tokens:
            raise EvalError("hindleymilner: عبارت تهی است")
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
                    f"hindleymilner: «{kind}» انتظار می‌رفت")
            advance()

        # AST: ('int',n) ('bool',b) ('var',x) ('lam',x,e)
        #      ('app',f,x) ('let',x,e1,e2) ('if',c,a,b)
        #      ('bin',op,l,r)
        def parse_expr():
            depth[0] += 1
            if depth[0] > 300:
                depth[0] -= 1
                raise EvalError(
                    "hindleymilner: تودرتویی عبارت بیش از اندازه است")
            try:
                kind = peek()[0]
                if kind == "fun":
                    advance()
                    if peek()[0] != "id":
                        raise EvalError(
                            "hindleymilner: پس از fun نام متغیر لازم است")
                    name = advance()[1]
                    expect("->")
                    return ("lam", name, parse_expr())
                if kind == "let":
                    advance()
                    if peek()[0] != "id":
                        raise EvalError(
                            "hindleymilner: پس از let نام متغیر لازم است")
                    name = advance()[1]
                    expect("=")
                    bound = parse_expr()
                    expect("in")
                    return ("let", name, bound, parse_expr())
                if kind == "if":
                    advance()
                    cond = parse_expr()
                    expect("then")
                    yes = parse_expr()
                    expect("else")
                    return ("if", cond, yes, parse_expr())
                node = parse_app()
                while peek()[0] in ("+", "-", "*", "<", "=="):
                    op = advance()[0]
                    rhs = parse_app()
                    node = ("bin", op, node, rhs)
                return node
            finally:
                depth[0] -= 1

        def parse_app():
            node = parse_atom()
            while peek()[0] in ("id", "int", "true", "false", "("):
                node = ("app", node, parse_atom())
            return node

        def parse_atom():
            kind, val = advance()
            if kind == "int":
                return ("int", val)
            if kind in ("true", "false"):
                return ("bool", kind == "true")
            if kind == "id":
                return ("var", val)
            if kind == "(":
                node = parse_expr()
                expect(")")
                return node
            raise EvalError(
                "hindleymilner: آغاز عبارت نامعتبر است"
                + (f": «{val}»" if val else " (پایان متن)"))

        ast = parse_expr()
        if idx[0] != len(tokens):
            raise EvalError(
                "hindleymilner: پس از عبارت کامل نشانهٔ اضافی مانده است")

        # ---- Algorithm W ----
        subst = {}          # var id -> type
        counter = [0]

        def fresh():
            counter[0] += 1
            return ("var", counter[0])

        def prune(t):
            while t[0] == "var" and t[1] in subst:
                t = subst[t[1]]
            return t

        def occurs(vid, t):
            t = prune(t)
            if t[0] == "var":
                return t[1] == vid
            if t[0] == "fun":
                return occurs(vid, t[1]) or occurs(vid, t[2])
            return False

        def unify(t1, t2):
            t1, t2 = prune(t1), prune(t2)
            if t1[0] == "var" and t2[0] == "var" and t1[1] == t2[1]:
                return
            if t1[0] == "var":
                if occurs(t1[1], t2):
                    raise EvalError(
                        "hindleymilner: بررسی رخداد رد شد؛ نوع "
                        "بی‌نهایت لازم می‌شود (مانند x x)")
                subst[t1[1]] = t2
                return
            if t2[0] == "var":
                unify(t2, t1)
                return
            if t1[0] != t2[0]:
                raise EvalError(
                    "hindleymilner: ناسازگاری نوع: "
                    f"{show(t1, {})} با {show(t2, {})} یکی نمی‌شود")
            if t1[0] == "fun":
                unify(t1[1], t2[1])
                unify(t1[2], t2[2])

        def free_vars(t, acc):
            t = prune(t)
            if t[0] == "var":
                acc.add(t[1])
            elif t[0] == "fun":
                free_vars(t[1], acc)
                free_vars(t[2], acc)
            return acc

        # scheme = (quantified frozenset, type)
        def generalize(env, t):
            env_free = set()
            for quantified, et in env.values():
                free_vars(et, env_free)
                env_free -= quantified
            return (frozenset(free_vars(t, set()) - env_free), t)

        def instantiate(scheme):
            quantified, t = scheme
            mapping = {v: fresh() for v in quantified}

            def copy(tt):
                tt = prune(tt)
                if tt[0] == "var":
                    return mapping.get(tt[1], tt)
                if tt[0] == "fun":
                    return ("fun", copy(tt[1]), copy(tt[2]))
                return tt
            return copy(t)

        INT, BOOL = ("int",), ("bool",)

        def infer(env, node):
            tag = node[0]
            if tag == "int":
                return INT
            if tag == "bool":
                return BOOL
            if tag == "var":
                if node[1] not in env:
                    raise EvalError(
                        f"hindleymilner: متغیر آزاد «{node[1]}» "
                        "تعریف نشده است")
                return instantiate(env[node[1]])
            if tag == "lam":
                arg = fresh()
                inner = dict(env)
                inner[node[1]] = (frozenset(), arg)
                return ("fun", arg, infer(inner, node[2]))
            if tag == "app":
                fn_t = infer(env, node[1])
                arg_t = infer(env, node[2])
                result = fresh()
                unify(fn_t, ("fun", arg_t, result))
                return result
            if tag == "let":
                bound_t = infer(env, node[2])
                inner = dict(env)
                inner[node[1]] = generalize(env, bound_t)
                return infer(inner, node[3])
            if tag == "if":
                unify(infer(env, node[1]), BOOL)
                yes_t = infer(env, node[2])
                unify(yes_t, infer(env, node[3]))
                return yes_t
            # bin
            op = node[1]
            left_t = infer(env, node[2])
            right_t = infer(env, node[3])
            if op == "==":
                unify(left_t, right_t)
                return BOOL
            unify(left_t, INT)
            unify(right_t, INT)
            return BOOL if op == "<" else INT

        def show(t, names):
            t = prune(t)
            if t[0] in ("int", "bool"):
                return t[0]
            if t[0] == "var":
                if t[1] not in names:
                    k = len(names)
                    names[t[1]] = "'" + chr(ord("a") + k % 26) + (
                        str(k // 26) if k >= 26 else "")
                return names[t[1]]
            left = show(t[1], names)
            if prune(t[1])[0] == "fun":
                left = f"({left})"
            return f"{left} -> {show(t[2], names)}"

        result_t = infer({}, ast)
        names = {}
        type_text = show(result_t, names)
        fields = ["type", "nTypeVars", "nFreshVars"]
        row = {
            "type": type_text,
            "nTypeVars": num(len(names)),
            "nFreshVars": num(counter[0]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [type_text, info])

    return {
        "hindleymilner": (
            hindleymilner,
            "[type, info] = hindleymilner(text)\n"
            "استنتاج نوع هیندلی-میلنر (الگوریتم W): حساب لامبدای "
            "کوچک با عدد صحیح و بولی، fun x -> e، اعمال با کنارهم‌"
            "نشینی، let با تعمیم چندریختی، if و عملگرهای + و - و * "
            "و < و == چندریختی. نوع اصلی با نام‌های متعارف ‎'a‎ و "
            "‎'b‎ به ترتیب نخستین ظهور برمی‌گردد؛ بررسی رخداد "
            "عبارت‌هایی چون fun x -> x x را که نوع بی‌نهایت "
            "می‌خواهند رد می‌کند و ناسازگاری نوع خطای صریح است.\n"
            "مثال: [type, info] = hindleymilner("
            "'let id = fun x -> x in id 3')",
            (1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
