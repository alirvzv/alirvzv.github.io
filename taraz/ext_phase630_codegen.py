"""Phase 630: C code generation for the scalar subset.

generateC transpiles a user function (or anonymous handle) to C99:
scalar double variables, assignments, if/elseif/else, for over a
range, while, switch, return/break/continue, arithmetic and the
math.h function set.  Calls to other user functions become calls to
same-named C functions (generate those too).  Anything outside the
subset -- matrices, cells, strings, indexing, disp -- is reported
by codegenInfo and refused by generateC with the full list, never
silently mistranslated.  Multiple outputs become pointer parameters.
"""
import re

MATH1 = {"sin": "sin", "cos": "cos", "tan": "tan", "asin": "asin",
         "acos": "acos", "atan": "atan", "sinh": "sinh",
         "cosh": "cosh", "tanh": "tanh", "exp": "exp", "log": "log",
         "log2": "log2", "log10": "log10", "sqrt": "sqrt",
         "abs": "fabs", "floor": "floor", "ceil": "ceil",
         "round": "round", "fix": "trunc"}
MATH2 = {"atan2": "atan2", "hypot": "hypot", "min": "fmin",
         "max": "fmax", "rem": "fmod", "pow": "pow"}
C_KEYWORDS = {"auto", "break", "case", "char", "const", "continue",
              "default", "do", "double", "else", "enum", "extern",
              "float", "for", "goto", "if", "inline", "int", "long",
              "register", "restrict", "return", "short", "signed",
              "sizeof", "static", "struct", "switch", "typedef",
              "union", "unsigned", "void", "volatile", "while",
              "_Bool", "_Complex", "_Imaginary"}
CONSTANTS = {"pi": "3.14159265358979323846", "inf": "INFINITY",
             "Inf": "INFINITY", "nan": "NAN", "NaN": "NAN",
             "true": "1.0", "false": "0.0"}


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def cellstr(names):
        names = list(names)
        return CellArray([[n] for n in names]) if names \
            else CellArray([])

    def c_name(name):
        return name + "_taraz" if name in C_KEYWORDS else name

    def resolve_function(it, v, fname):
        """(name, params, outputs, body_statements)"""
        name = text_of(v)
        if name is not None:
            if name not in it.functions:
                raise EvalError(
                    f"{fname}: تابع کاربر '{name}' تعریف نشده است؛ "
                    "نام تابع تعریف‌شده یا دستگیره بده")
            params, outputs, body = it.functions[name][:3]
            return name, list(params), list(outputs), body
        if type(v).__name__ == "FunctionHandle":
            if v.nested is not None:
                d = v.nested
                return d.name, list(d.params), list(d.outputs), d.body
            if v.name is not None:
                return resolve_function(it, v.name, fname)
            # anonymous: one expression, one output named y
            return "taraz_anon", list(v.params), ["y"], [
                ("assign", "y", v.body, 1, True)]
        raise EvalError(
            f"{fname}: نام تابع کاربر یا دستگیره می‌خواهد")

    # ---- analysis ----------------------------------------------------
    def analyze(it, params, outputs, body):
        unsupported = []
        assigned = set()
        reads = set()
        external = set()
        helpers = set()
        statements = [0]

        def note(what):
            if what not in unsupported:
                unsupported.append(what)

        def expr(node):
            kind = node[0]
            if kind == "num":
                if isinstance(node[1], complex):
                    note("عدد مختلط")
            elif kind == "var":
                if node[1] in ("i", "j"):
                    note("واحد موهومی i/j (مختلط)")
                elif node[1] not in CONSTANTS:
                    reads.add(node[1])
            elif kind == "bin":
                expr(node[2]); expr(node[3])
            elif kind == "un":
                expr(node[2])
            elif kind in ("transpose", "ctranspose"):
                expr(node[1])
            elif kind == "call":
                fname, args = node[1], node[2]
                if fname in assigned or fname in params:
                    note(f"اندیس‌گذاری {fname}(...) روی متغیر")
                elif fname in MATH1:
                    if len(args) != 1:
                        note(f"{fname} با {len(args)} ورودی")
                elif fname in MATH2:
                    if len(args) != 2:
                        note(f"{fname} با {len(args)} ورودی")
                elif fname == "sign":
                    helpers.add("sign")
                    if len(args) != 1:
                        note("sign با شمار ورودی نادرست")
                elif fname == "mod":
                    helpers.add("mod")
                    if len(args) != 2:
                        note("mod با شمار ورودی نادرست")
                elif fname in ("real", "conj"):
                    if len(args) != 1:
                        note(f"{fname} با شمار ورودی نادرست")
                elif fname == "imag":
                    if len(args) != 1:
                        note("imag با شمار ورودی نادرست")
                elif fname in it.functions:
                    external.add(fname)
                else:
                    note(f"فراخوانی {fname} (بیرون از مجموعهٔ ریاضی C)")
                for arg in args:
                    expr(arg)
            elif kind == "range":
                note("بازهٔ : بیرون از حلقهٔ for")
                expr(node[1]); expr(node[3])
                if node[2] is not None:
                    expr(node[2])
            elif kind == "matrix":
                note("ماتریس [...]")
            elif kind == "cell":
                note("سلول {...}")
            elif kind in ("str", "string"):
                note("رشته")
            elif kind == "field":
                note("دسترسی فیلد/ویژگی با نقطه")
            elif kind == "cellindex":
                note("اندیس سلولی {...}")
            elif kind == "call_expr":
                note("فراخوانی نتیجهٔ عبارت")
            elif kind == "anon":
                note("تابع بی‌نام در بدن")
            elif kind == "fhandle":
                note("دستگیرهٔ تابع در بدن")
            elif kind == "colon":
                note("دونقطهٔ تنها")
            else:
                note(f"عبارت {kind}")

        def stmts(body_list):
            for st in body_list:
                statements[0] += 1
                kind = st[0]
                if kind == "assign":
                    assigned.add(st[1])
                    expr(st[2])
                elif kind == "expr":
                    node = st[1]
                    if node[0] == "var" and node[1] in (
                            "break", "continue"):
                        pass
                    elif node[0] == "call":
                        expr(node)
                    else:
                        note("عبارت تنها در بدن")
                        expr(node)
                elif kind == "if":
                    for cond, branch in st[1]:
                        expr(cond)
                        stmts(branch)
                    stmts(st[2])
                elif kind == "for":
                    assigned.add(st[1])
                    rng = st[2]
                    if rng[0] != "range":
                        note("for روی غیربازه")
                        expr(rng)
                    else:
                        expr(rng[1]); expr(rng[3])
                        if rng[2] is not None:
                            expr(rng[2])
                    stmts(st[3])
                elif kind == "while":
                    expr(st[1])
                    stmts(st[2])
                elif kind == "switch":
                    expr(st[1])
                    for case_expr, branch in st[2]:
                        if case_expr[0] == "cell":
                            for row in case_expr[1]:
                                for c in row:
                                    expr(c)
                        else:
                            expr(case_expr)
                        stmts(branch)
                    stmts(st[3])
                elif kind == "return":
                    pass
                elif kind in ("global", "persistent"):
                    note(f"اعلان {kind}")
                elif kind == "function":
                    note("تابع تو‌در‌تو")
                elif kind == "classdef":
                    note("classdef در بدن")
                elif kind == "try":
                    note("try/catch")
                elif kind in ("iassign", "cassign", "lassign",
                              "massign"):
                    note("انتساب اندیس‌دار/چندخروجی")
                else:
                    note(f"دستور {kind}")

        stmts(body)
        if "varargin" in params or "varargout" in outputs:
            note("varargin/varargout")
        known = set(params) | assigned | set(outputs)
        for name in sorted(reads - known):
            note(f"متغیر تعریف‌نشدهٔ {name}")
        return {
            "unsupported": unsupported,
            "assigned": assigned,
            "external": external,
            "helpers": helpers,
            "statements": statements[0],
        }

    # ---- emission -----------------------------------------------------
    def emit(it, name, params, outputs, body, info, cname):
        multi = len(outputs) != 1
        out_params = outputs if multi else []
        lines = []
        helpers = info["helpers"]
        lines.append("/* Generated by Taraz codegen: scalar double "
                     "subset of the source function. */")
        lines.append("#include <math.h>")
        lines.append("")
        if "sign" in helpers:
            lines.append("static double taraz_sign(double x) {")
            lines.append("    return (x > 0.0) - (x < 0.0);")
            lines.append("}")
            lines.append("")
        if "mod" in helpers:
            lines.append("static double taraz_mod(double x, double y) {")
            lines.append("    double r = fmod(x, y);")
            lines.append("    return (r != 0.0 && ((r < 0.0) != "
                         "(y < 0.0))) ? r + y : r;")
            lines.append("}")
            lines.append("")

        def var_ref(var):
            if var in out_params:
                return f"(*{c_name(var)})"
            return c_name(var)

        def expr(node):
            kind = node[0]
            if kind == "num":
                x = float(node[1])
                return repr(x) if x != int(x) or abs(x) >= 1e15 \
                    else f"{x:.1f}"
            if kind == "var":
                if node[1] in CONSTANTS:
                    return CONSTANTS[node[1]]
                return var_ref(node[1])
            if kind == "bin":
                op, left, right = node[1], expr(node[2]), expr(node[3])
                if op in ("^", ".^"):
                    return f"pow({left}, {right})"
                if op in ("\\", ".\\"):
                    return f"({right} / {left})"
                cmap = {".*": "*", "./": "/", "~=": "!=",
                        "&": "&&", "|": "||"}
                return f"({left} {cmap.get(op, op)} {right})"
            if kind == "un":
                op = "!" if node[1] == "~" else node[1]
                return f"({op}{expr(node[2])})"
            if kind in ("transpose", "ctranspose"):
                return expr(node[1])  # real scalar: identity
            if kind == "call":
                fname, args = node[1], [expr(x) for x in node[2]]
                if fname in MATH1:
                    return f"{MATH1[fname]}({args[0]})"
                if fname in MATH2:
                    return f"{MATH2[fname]}({args[0]}, {args[1]})"
                if fname == "sign":
                    return f"taraz_sign({args[0]})"
                if fname == "mod":
                    return f"taraz_mod({args[0]}, {args[1]})"
                if fname in ("real", "conj"):
                    return args[0]
                if fname == "imag":
                    return "0.0"
                return f"{c_name(fname)}({', '.join(args)})"
            raise EvalError(f"codegen: عبارت {kind} پشتیبانی نمی‌شود")

        def cond(node):
            return f"({expr(node)}) != 0.0"

        loop_seq = [0]

        def stmts(body_list, indent):
            pad = "    " * indent
            for st in body_list:
                kind = st[0]
                if kind == "assign":
                    lines.append(
                        f"{pad}{var_ref(st[1])} = {expr(st[2])};")
                elif kind == "expr":
                    node = st[1]
                    if node[0] == "var" and node[1] in (
                            "break", "continue"):
                        lines.append(f"{pad}{node[1]};")
                    else:
                        lines.append(f"{pad}{expr(node)};")
                elif kind == "if":
                    for i, (c, branch) in enumerate(st[1]):
                        kw = "if" if i == 0 else "} else if"
                        lines.append(f"{pad}{kw} ({cond(c)}) {{")
                        stmts(branch, indent + 1)
                    if st[2]:
                        lines.append(f"{pad}}} else {{")
                        stmts(st[2], indent + 1)
                    lines.append(f"{pad}}}")
                elif kind == "for":
                    loop_seq[0] += 1
                    n = loop_seq[0]
                    rng = st[2]
                    step = expr(rng[2]) if rng[2] is not None else "1.0"
                    lines.append(
                        f"{pad}double __taraz_end_{n} = "
                        f"{expr(rng[3])};")
                    lines.append(
                        f"{pad}double __taraz_step_{n} = {step};")
                    var = var_ref(st[1])
                    lines.append(
                        f"{pad}for ({var} = {expr(rng[1])}; "
                        f"(__taraz_step_{n} > 0.0 && {var} <= "
                        f"__taraz_end_{n}) || (__taraz_step_{n} < 0.0 "
                        f"&& {var} >= __taraz_end_{n}); "
                        f"{var} += __taraz_step_{n}) {{")
                    stmts(st[3], indent + 1)
                    lines.append(f"{pad}}}")
                elif kind == "while":
                    lines.append(f"{pad}while ({cond(st[1])}) {{")
                    stmts(st[2], indent + 1)
                    lines.append(f"{pad}}}")
                elif kind == "switch":
                    subject = expr(st[1])
                    for i, (case_expr, branch) in enumerate(st[2]):
                        if case_expr[0] == "cell":
                            tests = " || ".join(
                                f"({subject}) == ({expr(c)})"
                                for row in case_expr[1] for c in row)
                        else:
                            tests = f"({subject}) == ({expr(case_expr)})"
                        kw = "if" if i == 0 else "} else if"
                        lines.append(f"{pad}{kw} ({tests}) {{")
                        stmts(branch, indent + 1)
                    if st[3]:
                        lines.append(f"{pad}}} else {{")
                        stmts(st[3], indent + 1)
                    lines.append(f"{pad}}}")
                elif kind == "return":
                    if len(outputs) == 1:
                        lines.append(
                            f"{pad}return {var_ref(outputs[0])};")
                    else:
                        lines.append(f"{pad}return;")
                else:
                    raise EvalError(
                        f"codegen: دستور {kind} پشتیبانی نمی‌شود")

        sig_params = [f"double {c_name(p)}" for p in params] + \
            [f"double *{c_name(o)}" for o in out_params]
        ret = "double" if len(outputs) == 1 else "void"
        signature = f"{ret} {cname}({', '.join(sig_params) or 'void'})"
        lines.append(signature + " {")
        locals_ = sorted((info["assigned"] | set(outputs))
                         - set(params) - set(out_params))
        for var in locals_:
            lines.append(f"    double {c_name(var)} = 0.0;")
        stmts(body, 1)
        if len(outputs) == 1:
            lines.append(f"    return {var_ref(outputs[0])};")
        lines.append("}")
        return "\n".join(lines) + "\n", signature

    def codegen_info(it, a):
        if len(a) != 1:
            raise EvalError(
                "codegenInfo یک ورودی می‌خواهد: info = codegenInfo('f')")
        name, params, outputs, body = resolve_function(
            it, a[0], "codegenInfo")
        info = analyze(it, params, outputs, body)
        fields = ["FunctionName", "Supported", "Unsupported",
                  "Inputs", "Outputs", "StatementCount",
                  "ExternalCalls"]
        row = {
            "FunctionName": name,
            "Supported": H["logical_scalar"](not info["unsupported"]),
            "Unsupported": cellstr(info["unsupported"]),
            "Inputs": cellstr(params),
            "Outputs": cellstr(outputs),
            "StatementCount": num(info["statements"]),
            "ExternalCalls": cellstr(sorted(info["external"])),
        }
        return StructArray(fields, [[row]])

    def generate_c(it, a):
        if not a:
            raise EvalError(
                "generateC دست‌کم یک ورودی می‌خواهد: "
                "[code, info] = generateC('f')")
        name, params, outputs, body = resolve_function(
            it, a[0], "generateC")
        opts = H["name_value"]("generateC", list(a[1:]), ["Name"]) \
            if len(a) > 1 else {}
        cname = text_of(opts["Name"]) if "Name" in opts else c_name(name)
        if cname is None or not re.fullmatch(r"[A-Za-z_]\w*", cname) \
                or cname in C_KEYWORDS:
            raise EvalError(
                f"generateC: نام C '{cname}' شناسهٔ معتبر نیست")
        info = analyze(it, params, outputs, body)
        if info["unsupported"]:
            raise EvalError(
                "generateC: بیرون از زیرمجموعهٔ اسکالر C است: "
                + "؛ ".join(info["unsupported"])
                + " (codegenInfo را ببین)")
        code, signature = emit(it, name, params, outputs, body, info,
                               cname)
        fields = ["FunctionName", "Signature", "Inputs", "Outputs",
                  "Lines", "ExternalCalls"]
        row = {
            "FunctionName": name,
            "Signature": signature,
            "Inputs": cellstr(params),
            "Outputs": cellstr(outputs),
            "Lines": num(code.count("\n")),
            "ExternalCalls": cellstr(sorted(info["external"])),
        }
        return H["multi_out"](
            it, [code, StructArray(fields, [[row]])])

    demo = ("function y = poly(x); y = x^2 + 2*x + 1; end; ")
    return {
        "generateC": (
            generate_c,
            "[code, info] = generateC('f'[, 'Name', 'c_name'])\n"
            "تابع کاربر (یا دستگیرهٔ بی‌نام) را به C99 بدل می‌کند: "
            "متغیر اسکالر double، انتساب، if/elseif/else، for روی "
            "بازه، while، switch، return/break/continue و تابع‌های "
            "math.h؛ چندخروجی پارامتر اشاره‌گری می‌شود و فراخوانی "
            "تابع کاربر دیگر فراخوانی C هم‌نام است. بیرون از این "
            "زیرمجموعه (ماتریس، سلول، رشته، اندیس، disp) با فهرست "
            "کامل خطاست، نه ترجمهٔ خاموش.\n"
            f"مثال: {demo}[code, info] = generateC('poly')",
            (-1, 2), "تابع"),
        "codegenInfo": (
            codegen_info,
            "info = codegenInfo('f')\n"
            "پیش از تولید کد: Supported، فهرست Unsupported (هر سازهٔ "
            "بیرون از زیرمجموعهٔ اسکالر C)، ورودی و خروجی، شمار "
            "دستورها و فراخوانی‌های بیرونی.\n"
            f"مثال: {demo}info = codegenInfo('poly')",
            (1, 1), "تابع"),
    }
