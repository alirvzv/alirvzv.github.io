"""Phase 229: JSONPath queries over JSON text or MATLAB values.

Supported: $ root, .name and ['name'] child, [i] index (0-based,
JSON convention), [*] and .* wildcard, ..name and ..* recursive
descent, and filters [?(@.field op literal)] with op one of
> >= < <= == != and a number, 'string', true, false or null
literal. One match is returned unwrapped, several as a cell row,
none as [] with found = 0."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    import json as _json
    import re as _re

    # ---------- MATLAB value -> plain Python ----------
    def to_python(v):
        if isinstance(v, H["StructArray"]):
            rows = [{f: to_python(d[f]) for f in v.fields}
                    for row in v.data for d in row]
            return rows[0] if len(rows) == 1 else rows
        if isinstance(v, H["CellArray"]):
            if v.shape[0] == 1:
                return [to_python(x) for x in v.data[0]]
            if v.shape[1] == 1:
                return [to_python(x) for x in v.flat_column_major()]
            return [[to_python(x) for x in row] for row in v.data]
        if isinstance(v, H["StringArray"]):
            flat = [x for row in v.data for x in row]
            return flat[0] if len(flat) == 1 else flat
        if isinstance(v, str):
            return v
        a = H["as_array"](v)
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(
                "jsonpath: منبع باید متن JSON یا struct و سلول و "
                "ماتریس باشد")
        a = np.asarray(a)
        if a.size == 0:
            return None
        if a.dtype == bool:
            return bool(a.item()) if a.size == 1 else \
                [bool(x) for x in a.ravel()]
        a = a.astype(float)
        if a.size == 1:
            return float(a.item())
        if min(a.shape) == 1:
            return [float(x) for x in a.ravel()]
        return [[float(x) for x in row] for row in a.tolist()]

    # ---------- plain Python -> MATLAB value ----------
    _FIELD = _re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

    def to_matlab(v):
        if isinstance(v, dict):
            fields = []
            for key in v:
                f = key if _FIELD.match(key) else \
                    _re.sub(r"[^A-Za-z0-9_]", "_", key)
                if not f or f[0].isdigit():
                    f = "x" + f
                fields.append(f[:63])
            return H["StructArray"](fields, [[{
                f: to_matlab(v[k])
                for f, k in zip(fields, v.keys())}]])
        if isinstance(v, list):
            if not v:
                return H["empty_array"]()
            if all(isinstance(x, (int, float))
                   and not isinstance(x, bool) for x in v):
                return np.array([[float(x) for x in v]])
            return H["CellArray"]([[to_matlab(x) for x in v]])
        if isinstance(v, bool):
            return H["logical_scalar"](v)
        if v is None:
            return H["empty_array"]()
        if isinstance(v, (int, float)):
            return np.array([[float(v)]])
        return v

    # ---------- path parser ----------
    _NAME = _re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    _FILTER = _re.compile(
        r"\[\?\(@\.([A-Za-z_][A-Za-z0-9_]*)\s*"
        r"(>=|<=|==|!=|>|<)\s*"
        r"('[^']*'|\"[^\"]*\"|true|false|null|"
        r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\)\]")

    def parse_path(path):
        """Steps: ('child', name) ('index', i) ('wild',)
        ('deep', name-or-None) ('filter', field, op, literal)."""
        if not path.startswith("$"):
            raise EvalError(
                "jsonpath: مسیر با $ آغاز می‌شود؛ مثل $.a.b[0]")
        steps, i, n = [], 1, len(path)
        while i < n:
            if path.startswith("..", i):
                i += 2
                if i < n and path[i] == "*":
                    steps.append(("deep", None)); i += 1
                else:
                    m = _NAME.match(path, i)
                    if not m:
                        raise EvalError(
                            "jsonpath: پس از .. نام فیلد یا * می‌آید")
                    steps.append(("deep", m.group())); i = m.end()
            elif path[i] == ".":
                i += 1
                if i < n and path[i] == "*":
                    steps.append(("wild",)); i += 1
                else:
                    m = _NAME.match(path, i)
                    if not m:
                        raise EvalError(
                            "jsonpath: پس از . نام فیلد یا * می‌آید")
                    steps.append(("child", m.group())); i = m.end()
            elif path[i] == "[":
                m = _FILTER.match(path, i)
                if m:
                    field, op, lit = m.groups()
                    if lit[0] in "'\"":
                        value = lit[1:-1]
                    elif lit == "true":
                        value = True
                    elif lit == "false":
                        value = False
                    elif lit == "null":
                        value = None
                    else:
                        value = float(lit)
                    steps.append(("filter", field, op, value))
                    i = m.end()
                    continue
                end = path.find("]", i)
                if end < 0:
                    raise EvalError("jsonpath: [ بسته نشده است")
                inner = path[i + 1:end].strip()
                if inner == "*":
                    steps.append(("wild",))
                elif _re.fullmatch(r"-?\d+", inner):
                    steps.append(("index", int(inner)))
                elif len(inner) >= 2 and inner[0] in "'\"" and \
                        inner[-1] == inner[0]:
                    steps.append(("child", inner[1:-1]))
                else:
                    raise EvalError(
                        f"jsonpath: بخش [{inner}] شناخته نیست؛ "
                        "اندیس، *، 'نام' یا فیلتر [?(@.f>1)] بده")
                i = end + 1
            else:
                raise EvalError(
                    f"jsonpath: نویسهٔ «{path[i]}» در مسیر جای "
                    "درستی ندارد")
        return steps

    def compare(val, op, lit):
        if isinstance(val, bool) or isinstance(lit, bool):
            if op == "==":
                return val is lit
            if op == "!=":
                return val is not lit
            return False
        if val is None or lit is None:
            return (val is None and lit is None) if op == "==" else \
                (val is not None or lit is not None) if op == "!=" \
                else False
        if isinstance(val, (int, float)) and \
                isinstance(lit, (int, float)):
            pass
        elif isinstance(val, str) and isinstance(lit, str):
            if op not in ("==", "!="):
                return False
        else:
            return op == "!="
        return {">": val > lit, ">=": val >= lit, "<": val < lit,
                "<=": val <= lit, "==": val == lit,
                "!=": val != lit}[op]

    def walk_deep(node, name, out):
        if isinstance(node, dict):
            for key, val in node.items():
                if name is None or key == name:
                    out.append(val)
                walk_deep(val, name, out)
        elif isinstance(node, list):
            for item in node:
                if name is None:
                    out.append(item)
                walk_deep(item, name, out)

    def apply_step(nodes, step):
        out = []
        kind = step[0]
        for node in nodes:
            if kind == "child":
                if isinstance(node, dict) and step[1] in node:
                    out.append(node[step[1]])
            elif kind == "index":
                if isinstance(node, list):
                    idx = step[1] if step[1] >= 0 \
                        else len(node) + step[1]
                    if 0 <= idx < len(node):
                        out.append(node[idx])
            elif kind == "wild":
                if isinstance(node, dict):
                    out.extend(node.values())
                elif isinstance(node, list):
                    out.extend(node)
            elif kind == "deep":
                walk_deep(node, step[1], out)
            elif kind == "filter":
                _, field, op, lit = step
                items = node if isinstance(node, list) else [node]
                for item in items:
                    if isinstance(item, dict) and field in item and \
                            compare(item[field], op, lit):
                        out.append(item)
        return out

    def jsonpath(it, a):
        if len(a) != 2:
            raise EvalError(
                "jsonpath دو ورودی می‌خواهد: "
                "[value, found] = jsonpath(src, path)")
        text = H["text_of"](a[0])
        if text is not None:
            try:
                root = _json.loads(text)
            except ValueError as e:
                raise EvalError(
                    f"jsonpath: متن JSON معتبر نیست ({e.msg} در "
                    f"نویسهٔ {e.pos})")
        else:
            root = to_python(a[0])
        path = H["text_of"](a[1])
        if path is None or not path.strip():
            raise EvalError("jsonpath: مسیر رشتهٔ ناتهی است")
        nodes = [root]
        for step in parse_path(path.strip()):
            nodes = apply_step(nodes, step)
            if not nodes:
                break
        found = np.array([[float(len(nodes))]])
        if not nodes:
            value = H["empty_array"]()
        elif len(nodes) == 1:
            value = to_matlab(nodes[0])
        else:
            value = H["CellArray"]([[to_matlab(x) for x in nodes]])
        return H["multi_out"](it, [value, found])

    help_text = (
        "[value, found] = jsonpath(src, path)\n"
        "پرس‌وجوی JSONPath روی متن JSON یا مقدار struct و سلول و "
        "ماتریس: $ ریشه، .name و ['name'] فرزند، [i] اندیس "
        "0-مبنا به رسم JSON (منفی از انتها)، [*] و .* همهٔ فرزندان، "
        "..name و ..* جست‌وجوی بازگشتی در همهٔ ژرفاها و فیلتر "
        "[?(@.field>10)] با عملگرهای > و >= و < و <= و == و != و "
        "مقدار عددی یا رشته‌ای یا true و false و null پشتیبانی "
        "می‌شود. یک تطابق بی‌پوشش برمی‌گردد (عدد اسکالر، رشته char، "
        "شیء struct، آرایهٔ عددی بردار سطری)، چند تطابق سلول سطری "
        "و هیچ تطابق ماتریس تهی با found برابر 0 است؛ found شمار "
        "تطابق‌هاست. کلید نامعتبر برای نام فیلد با _ پاک‌سازی "
        "می‌شود. خروجی تکی همان value است.\n"
        "مثال: [v, found] = jsonpath("
        "'{\"a\": {\"b\": [10, 20]}}', '$.a.b[1]')")
    return {"jsonpath": (jsonpath, help_text, (2, 2), "فایل و زمان")}
