"""Phase 878: constant folding (constfold).

constfold('2*3+x+4*5') folds every constant subtree at compile
time, combines constant terms across + and - (x+6+20 -> x+26)
and constant factors across * (y*2*3 -> 6*y), applies the
identities x+0, x*1, x*0, x/1, x^1, x^0 and double negation,
and returns the folded source plus fold/node accounting.
Expressions are pure arithmetic over names and the whitelisted
math calls; ^ is power.
"""
import ast
import math

_FUNCS = {"sin": math.sin, "cos": math.cos, "exp": math.exp,
          "log": math.log, "sqrt": math.sqrt, "abs": abs,
          "tanh": math.tanh}
_PREC = {ast.Add: 1, ast.Sub: 1, ast.Mult: 2, ast.Div: 2,
         ast.Mod: 2, ast.Pow: 3}
_SYMBOL = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*",
           ast.Div: "/", ast.Mod: "%", ast.Pow: "^"}


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def is_const(node):
        return isinstance(node, ast.Constant)

    def const_node(value):
        return ast.Constant(value=float(value))

    def fmt(value):
        value = float(value)
        if value == int(value) and abs(value) < 1e15:
            return str(int(value))
        return repr(value)

    def split_const(node):
        """(rest, constant, n_const_terms) flattening an additive
        chain; rest is None when wholly constant."""
        terms = []

        def collect(n, sign):
            if isinstance(n, ast.BinOp) and isinstance(
                    n.op, (ast.Add, ast.Sub)):
                collect(n.left, sign)
                collect(n.right, sign if isinstance(
                    n.op, ast.Add) else -sign)
            elif is_const(n):
                terms.append((sign, float(n.value)))
            else:
                terms.append((sign, n))

        collect(node, 1.0)
        constant = sum(s * v for s, v in terms
                       if isinstance(v, float))
        n_const = sum(1 for _, v in terms
                      if isinstance(v, float))
        rest = None
        for sign, value in terms:
            if isinstance(value, float):
                continue
            if rest is None:
                rest = value if sign > 0 else ast.UnaryOp(
                    op=ast.USub(), operand=value)
            else:
                rest = ast.BinOp(
                    left=rest,
                    op=ast.Add() if sign > 0 else ast.Sub(),
                    right=value)
        return rest, constant, n_const

    def split_factor(node):
        """(rest, factor) for a multiplicative chain."""
        if is_const(node):
            return None, float(node.value)
        if isinstance(node, ast.BinOp) and isinstance(
                node.op, ast.Mult):
            rest_l, f_l = split_factor(node.left)
            rest_r, f_r = split_factor(node.right)
            factor = f_l * f_r
            if rest_l is None:
                return rest_r, factor
            if rest_r is None:
                return rest_l, factor
            return ast.BinOp(left=rest_l, op=ast.Mult(),
                             right=rest_r), factor
        return node, 1.0

    def fold(node, counter):
        if isinstance(node, ast.Expression):
            return fold(node.body, counter)
        if is_const(node) or isinstance(node, ast.Name):
            return node
        if isinstance(node, ast.UnaryOp) and isinstance(
                node.op, (ast.UAdd, ast.USub)):
            operand = fold(node.operand, counter)
            if is_const(operand):
                counter[0] += 1
                value = float(operand.value)
                return const_node(
                    -value if isinstance(node.op, ast.USub)
                    else value)
            if isinstance(node.op, ast.USub) and isinstance(
                    operand, ast.UnaryOp) and isinstance(
                    operand.op, ast.USub):
                counter[0] += 1
                return operand.operand
            return ast.UnaryOp(op=node.op, operand=operand)
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) \
                    or node.func.id not in _FUNCS \
                    or len(node.args) != 1 or node.keywords:
                raise EvalError(
                    "constfold: فقط فراخوانی‌های sin cos exp log "
                    "sqrt abs tanh مجازند")
            arg = fold(node.args[0], counter)
            if is_const(arg):
                try:
                    value = _FUNCS[node.func.id](
                        float(arg.value))
                except (ValueError, OverflowError):
                    return ast.Call(func=node.func, args=[arg],
                                    keywords=[])
                counter[0] += 1
                return const_node(value)
            return ast.Call(func=node.func, args=[arg],
                            keywords=[])
        if isinstance(node, ast.BinOp) and type(node.op) in _PREC:
            left = fold(node.left, counter)
            right = fold(node.right, counter)
            if is_const(left) and is_const(right):
                x, y = float(left.value), float(right.value)
                try:
                    if isinstance(node.op, ast.Add):
                        value = x + y
                    elif isinstance(node.op, ast.Sub):
                        value = x - y
                    elif isinstance(node.op, ast.Mult):
                        value = x * y
                    elif isinstance(node.op, ast.Div):
                        value = x / y
                    elif isinstance(node.op, ast.Mod):
                        value = x % y
                    else:
                        value = x ** y
                except (ZeroDivisionError, OverflowError,
                        ValueError):
                    return ast.BinOp(left=left, op=node.op,
                                     right=right)
                if isinstance(value, complex):
                    return ast.BinOp(left=left, op=node.op,
                                     right=right)
                counter[0] += 1
                return const_node(value)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                whole = ast.BinOp(left=left, op=node.op,
                                  right=right)
                rest, c, n_const = split_const(whole)
                if rest is None:
                    counter[0] += 1
                    return const_node(c)
                if n_const:
                    if c == 0:
                        counter[0] += 1
                        return rest
                    counter[0] += 1
                    if c > 0:
                        return ast.BinOp(left=rest, op=ast.Add(),
                                         right=const_node(c))
                    return ast.BinOp(left=rest, op=ast.Sub(),
                                     right=const_node(-c))
                if is_const(right) and float(right.value) == 0:
                    counter[0] += 1
                    return left
                if is_const(left) and float(left.value) == 0 \
                        and isinstance(node.op, ast.Add):
                    counter[0] += 1
                    return right
                return whole
            if isinstance(node.op, ast.Mult):
                whole = ast.BinOp(left=left, op=node.op,
                                  right=right)
                rest, factor = split_factor(whole)
                if rest is None:
                    counter[0] += 1
                    return const_node(factor)
                if factor == 0:
                    counter[0] += 1
                    return const_node(0)
                if factor == 1:
                    if is_const(left) or is_const(right):
                        counter[0] += 1
                    return rest
                if rest is not whole:
                    counter[0] += 1
                    return ast.BinOp(left=const_node(factor),
                                     op=ast.Mult(), right=rest)
                return whole
            if isinstance(node.op, ast.Div) and is_const(right) \
                    and float(right.value) == 1:
                counter[0] += 1
                return left
            if isinstance(node.op, ast.Pow) and is_const(right):
                if float(right.value) == 1:
                    counter[0] += 1
                    return left
                if float(right.value) == 0:
                    counter[0] += 1
                    return const_node(1)
            return ast.BinOp(left=left, op=node.op, right=right)
        raise EvalError(
            "constfold: عبارت فقط حساب و نام و فراخوانی ریاضی "
            "مجاز را دارد")

    def render(node, parent_prec=0):
        if is_const(node):
            value = float(node.value)
            text = fmt(value)
            return f"({text})" if value < 0 and parent_prec > 1 \
                else text
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.UnaryOp):
            sign = "-" if isinstance(node.op, ast.USub) else "+"
            return sign + render(node.operand, 4)
        if isinstance(node, ast.Call):
            return f"{node.func.id}({render(node.args[0])})"
        prec = _PREC[type(node.op)]
        right_prec = prec if isinstance(node.op, ast.Pow) \
            else prec + 1
        text = (render(node.left, prec)
                + _SYMBOL[type(node.op)]
                + render(node.right, right_prec))
        return f"({text})" if prec < parent_prec else text

    def const_fold(it, a):
        if len(a) != 1:
            raise EvalError(
                "constfold یک عبارت رشته‌ای می‌خواهد: "
                "[s, info] = constfold('2*3+x')")
        source = H["text_of"](a[0])
        if source is None or not source.strip() \
                or len(source) > 500:
            raise EvalError("constfold: عبارت رشته‌ای ناتهی است")
        python_source = source.replace(".^", "**").replace(
            ".*", "*").replace("./", "/").replace("^", "**")
        try:
            tree = ast.parse(python_source, mode="eval")
        except SyntaxError:
            raise EvalError(
                "constfold: عبارت از نظر نحوی نادرست است") from None
        nodes_before = sum(1 for _ in ast.walk(tree)) - 1
        if nodes_before > 200:
            raise EvalError("constfold: عبارت بیش از اندازه پیچیده است")
        counter = [0]
        folded = fold(tree, counter)
        nodes_after = sum(1 for _ in ast.walk(
            ast.Expression(body=folded))) - 1
        fields = ["folds", "nodesBefore", "nodesAfter",
                  "reductionPercent"]
        row = {
            "folds": num(counter[0]),
            "nodesBefore": num(nodes_before),
            "nodesAfter": num(nodes_after),
            "reductionPercent": num(
                100.0 * (nodes_before - nodes_after)
                / nodes_before if nodes_before else 0),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [render(folded), info])

    return {
        "constfold": (
            const_fold,
            "[s, info] = constfold('expr')\n"
            "تاخوردن ثابت در زمان کامپایل: هر زیرعبارت ثابت حساب "
            "می‌شود، جمله‌های ثابت در جمع و تفریق یکی می‌شوند "
            "(x+6+20 می‌شود x+26)، عامل‌های ثابت در ضرب یکی "
            "می‌شوند (y*2*3 می‌شود 6*y) و همانی‌های x+0 و x*1 و "
            "x*0 و x/1 و x^1 و x^0 حذف می‌شوند. توان با ^ است. "
            "info شمار تاخوردن و گره‌های پیش و پس را دارد.\n"
            "مثال: [s, info] = constfold('2*3+x+4*5')",
            (1, 2), "سرعت و پروفایل"),
    }
