"""Phase 880: inlining with a cost model (inlineopt).

inlineopt(body, var, arg) substitutes arg for every occurrence
of var in body -- what a compiler does when it inlines a small
function -- but only when the result stays within a node budget
(maxCost, default 50).  A large argument substituted many times
would bloat the code (the classic inlining trap), so the call
is left un-inlined and the reason is reported instead of
silently exploding the expression.
"""
import ast
import copy
import re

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

    def parse(source, what):
        if source is None or not source.strip() \
                or len(source) > 500:
            raise EvalError(f"inlineopt: {what} رشته‌ای ناتهی است")
        python_source = source.replace(".^", "**").replace(
            ".*", "*").replace("./", "/").replace("^", "**")
        try:
            tree = ast.parse(python_source, mode="eval")
        except SyntaxError:
            raise EvalError(
                f"inlineopt: {what} از نظر نحوی نادرست است") from None
        if sum(1 for _ in ast.walk(tree)) > 200:
            raise EvalError(f"inlineopt: {what} بیش از اندازه پیچیده است")
        return tree.body

    def validate(node):
        if isinstance(node, (ast.Name, ast.Constant)):
            return
        if isinstance(node, ast.BinOp) and type(node.op) in _PREC:
            validate(node.left)
            validate(node.right)
            return
        if isinstance(node, ast.UnaryOp) and isinstance(
                node.op, (ast.UAdd, ast.USub)):
            validate(node.operand)
            return
        if isinstance(node, ast.Call) and isinstance(
                node.func, ast.Name) and not node.keywords:
            for arg in node.args:
                validate(arg)
            return
        raise EvalError(
            "inlineopt: عبارت فقط حساب و نام و فراخوانی را دارد")

    def node_count(node):
        return sum(1 for n in ast.walk(node)
                   if not isinstance(n, (ast.operator, ast.unaryop,
                                         ast.expr_context)))

    def render(node, parent_prec=0):
        if isinstance(node, ast.Constant):
            value = float(node.value)
            text = str(int(value)) if value == int(value) \
                else repr(value)
            return f"({text})" if value < 0 and parent_prec > 1 \
                else text
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.UnaryOp):
            sign = "-" if isinstance(node.op, ast.USub) else "+"
            return sign + render(node.operand, 4)
        if isinstance(node, ast.Call):
            args = ",".join(render(arg) for arg in node.args)
            return f"{node.func.id}({args})"
        prec = _PREC[type(node.op)]
        right_prec = prec if isinstance(node.op, ast.Pow) \
            else prec + 1
        text = (render(node.left, prec)
                + _SYMBOL[type(node.op)]
                + render(node.right, right_prec))
        return f"({text})" if prec < parent_prec else text

    def inline_opt(it, a):
        if len(a) not in (3, 4):
            raise EvalError(
                "inlineopt بدنه و متغیر و آرگومان می‌خواهد: "
                "[s, info] = inlineopt('x*x+1', 'x', 'a+b')")
        body = parse(H["text_of"](a[0]), "بدنه")
        var = H["text_of"](a[1])
        if var is None or not re.fullmatch(r"[A-Za-z]\w*",
                                           var.strip()):
            raise EvalError("inlineopt: متغیر نام معتبر است")
        var = var.strip()
        arg = parse(H["text_of"](a[2]), "آرگومان")
        validate(body)
        validate(arg)
        max_cost = 50
        if len(a) == 4:
            raw = H["scalar"](a[3])
            if raw != int(raw) or raw < 1:
                raise EvalError(
                    "inlineopt: سقف هزینه عدد صحیح مثبت است")
            max_cost = int(raw)
        occurrences = sum(1 for n in ast.walk(body)
                          if isinstance(n, ast.Name)
                          and n.id == var)
        body_nodes = node_count(body)
        arg_nodes = node_count(arg)
        result_nodes = body_nodes + occurrences * (arg_nodes - 1)
        if occurrences == 0:
            inlined, reason = 0, "متغیر در بدنه نیست"
            result = body
            result_nodes = body_nodes
        elif result_nodes > max_cost:
            inlined = 0
            reason = "هزینه از سقف گذشت؛ فراخوانی می‌ماند"
            result = body
        else:
            class Substitute(ast.NodeTransformer):
                def visit_Name(self, node):
                    if node.id == var:
                        return copy.deepcopy(arg)
                    return node

            result = Substitute().visit(copy.deepcopy(body))
            inlined, reason = 1, "درون‌خطی شد"
        fields = ["inlined", "substitutions", "bodyNodes",
                  "argNodes", "resultNodes", "maxCost", "reason"]
        row = {
            "inlined": num(inlined),
            "substitutions": num(occurrences if inlined else 0),
            "bodyNodes": num(body_nodes),
            "argNodes": num(arg_nodes),
            "resultNodes": num(result_nodes),
            "maxCost": num(max_cost),
            "reason": reason,
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [render(result), info])

    return {
        "inlineopt": (
            inline_opt,
            "[s, info] = inlineopt(body, var, arg [, maxCost])\n"
            "درون‌خطی‌سازی با مدل هزینه: arg جای هر رخداد var در "
            "body می‌نشیند، چنان‌که کامپایلر تابع کوچک را در "
            "فراخواننده می‌نشاند؛ اما تنها وقتی نتیجه در بودجهٔ "
            "گره maxCost (پیش‌فرض ۵۰) بگنجد. آرگومان بزرگ با "
            "رخداد بسیار کد را باد می‌کند، پس در آن حالت "
            "درون‌خطی نمی‌شود و دلیل در info.reason می‌آید.\n"
            "مثال: [s, info] = inlineopt('x*x+1', 'x', 'a+b')",
            (-1, 2), "سرعت و پروفایل"),
    }
