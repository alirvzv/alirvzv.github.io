"""Phase 228: basic YAML read/write (a documented subset).

yamlread parses block mappings and sequences by indentation,
inline [..] / {..} collections, quoted and plain scalars, numbers,
true/false and null, and comments. Anchors, tags and block scalars
(| >) are rejected with a clear error rather than misread. A
mapping becomes a struct (keys must be valid field names), a
sequence of numbers a row vector, a sequence of same-field mappings
a struct array, anything else a cell row. yamlwrite is the inverse
for structs, cells, matrices, char and logical values and returns
the number of bytes written."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    import json as _json
    import re as _re

    # ---------------- YAML subset parser ----------------
    def strip_comment(text):
        quote = None
        for i, ch in enumerate(text):
            if quote:
                if ch == quote:
                    quote = None
            elif ch in "'\"":
                quote = ch
            elif ch == "#" and (i == 0 or text[i - 1] in " \t"):
                return text[:i].rstrip()
        return text.rstrip()

    def split_top(text, lineno):
        parts, depth, quote, start = [], 0, None, 0
        for i, ch in enumerate(text):
            if quote:
                if ch == quote:
                    quote = None
            elif ch in "'\"":
                quote = ch
            elif ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
            elif ch == "," and depth == 0:
                parts.append(text[start:i].strip())
                start = i + 1
        parts.append(text[start:].strip())
        if quote or depth != 0:
            raise EvalError(
                f"yamlread: خط {lineno}: مجموعهٔ درون‌خطی ناتمام است")
        return parts

    def parse_scalar(text, lineno):
        t = text.strip()
        if t in ("", "~", "null", "Null", "NULL"):
            return None
        if t in ("true", "True", "TRUE"):
            return True
        if t in ("false", "False", "FALSE"):
            return False
        if t.startswith("[") and t.endswith("]"):
            inner = t[1:-1].strip()
            return [] if not inner else [
                parse_scalar(p, lineno) for p in split_top(inner, lineno)]
        if t.startswith("{") and t.endswith("}"):
            inner = t[1:-1].strip()
            out = {}
            if inner:
                for part in split_top(inner, lineno):
                    key, sep, val = part.partition(":")
                    if not sep:
                        raise EvalError(
                            f"yamlread: خط {lineno}: در نگاشت درون‌خطی "
                            "«:» نیست")
                    out[parse_key(key, lineno)] = parse_scalar(val, lineno)
            return out
        if len(t) >= 2 and t[0] == "'" and t[-1] == "'":
            return t[1:-1].replace("''", "'")
        if len(t) >= 2 and t[0] == '"' and t[-1] == '"':
            try:
                return _json.loads(t)
            except ValueError:
                raise EvalError(
                    f"yamlread: خط {lineno}: رشتهٔ دوقلاب نامعتبر است")
        if t[0] in "&*!|>":
            raise EvalError(
                f"yamlread: خط {lineno}: لنگر، برچسب و بلوک‌اسکالر "
                "در این زیرمجموعهٔ YAML پشتیبانی نمی‌شود")
        if _re.fullmatch(r"[-+]?\d+", t):
            return int(t)
        if t in (".inf", ".Inf", "+.inf"):
            return float("inf")
        if t in ("-.inf", "-.Inf"):
            return float("-inf")
        if t in (".nan", ".NaN"):
            return float("nan")
        if _re.fullmatch(
                r"[-+]?(\d+\.\d*|\.\d+|\d+)([eE][-+]?\d+)?", t) \
                and any(c in t for c in ".eE"):
            return float(t)
        return t

    def parse_key(text, lineno):
        key = parse_scalar(text, lineno)
        if not isinstance(key, str) or not key:
            raise EvalError(
                f"yamlread: خط {lineno}: کلید نگاشت باید رشته باشد")
        return key

    def split_key(text):
        """'key: value' -> (key, value) or None; colon must be
        followed by space or end-of-line, outside quotes/brackets."""
        quote, depth = None, 0
        for i, ch in enumerate(text):
            if quote:
                if ch == quote:
                    quote = None
            elif ch in "'\"":
                quote = ch
            elif ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
            elif ch == ":" and depth == 0 and (
                    i + 1 == len(text) or text[i + 1] == " "):
                return text[:i], text[i + 1:].strip()
        return None

    def parse_block(lines, i, indent):
        """lines: list of [indent, text, lineno]. Returns
        (value, next_index)."""
        if i >= len(lines):
            return None, i
        ind, text, lineno = lines[i]
        if ind < indent:
            return None, i
        if text == "-" or text.startswith("- "):
            out = []
            while i < len(lines) and lines[i][0] == indent and (
                    lines[i][1] == "-"
                    or lines[i][1].startswith("- ")):
                _, text, lineno = lines[i]
                rest = text[1:].strip()
                if not rest:
                    i += 1
                    if i < len(lines) and lines[i][0] > indent:
                        val, i = parse_block(lines, i, lines[i][0])
                    else:
                        val = None
                    out.append(val)
                else:
                    # Rewrite the item as a virtual line two spaces
                    # deeper so nested mappings/sequences align.
                    lines[i] = [indent + 2, rest, lineno]
                    val, i = parse_block(lines, i, indent + 2)
                    out.append(val)
            return out, i
        if split_key(text) is not None:
            out = {}
            while i < len(lines) and lines[i][0] == indent:
                _, text, lineno = lines[i]
                kv = split_key(text)
                if kv is None:
                    break
                key = parse_key(kv[0], lineno)
                if key in out:
                    raise EvalError(
                        f"yamlread: خط {lineno}: کلید «{key}» تکراری "
                        "است")
                i += 1
                if kv[1]:
                    out[key] = parse_scalar(kv[1], lineno)
                elif i < len(lines) and lines[i][0] > indent:
                    out[key], i = parse_block(lines, i, lines[i][0])
                elif i < len(lines) and lines[i][0] == indent and (
                        lines[i][1] == "-"
                        or lines[i][1].startswith("- ")):
                    out[key], i = parse_block(lines, i, indent)
                else:
                    out[key] = None
            return out, i
        return parse_scalar(text, lineno), i + 1

    def parse_yaml(text):
        lines = []
        for lineno, raw in enumerate(text.splitlines(), 1):
            if "\t" in raw[:len(raw) - len(raw.lstrip())]:
                raise EvalError(
                    f"yamlread: خط {lineno}: تورفتگی با تب در YAML "
                    "مجاز نیست؛ فاصله بگذار")
            stripped = strip_comment(raw)
            if not stripped.strip():
                continue
            content = stripped.strip()
            if content in ("---", "..."):
                continue
            indent = len(stripped) - len(stripped.lstrip(" "))
            lines.append([indent, content, lineno])
        if not lines:
            raise EvalError("yamlread: فایل تهی است")
        value, nxt = parse_block(lines, 0, lines[0][0])
        if nxt != len(lines):
            raise EvalError(
                f"yamlread: خط {lines[nxt][2]}: تورفتگی با ساختار "
                "پیشین نمی‌خواند")
        return value

    # ---------------- conversions ----------------
    _FIELD = _re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

    def to_matlab(v):
        if isinstance(v, dict):
            fields = list(v.keys())
            for f in fields:
                if not _FIELD.match(f) or len(f) > 63:
                    raise EvalError(
                        f"yamlread: کلید «{f}» نام فیلد معتبر "
                        "نیست؛ با حرف آغاز شود و فقط حرف، عدد و _ "
                        "داشته باشد")
            return H["StructArray"](
                fields, [[{f: to_matlab(v[f]) for f in fields}]])
        if isinstance(v, list):
            if not v:
                return H["empty_array"]()
            if all(isinstance(x, (int, float))
                   and not isinstance(x, bool) for x in v):
                return np.array([[float(x) for x in v]])
            if all(isinstance(x, dict) for x in v) and len(
                    {tuple(x.keys()) for x in v}) == 1:
                fields = list(v[0].keys())
                for f in fields:
                    if not _FIELD.match(f):
                        raise EvalError(
                            f"yamlread: کلید «{f}» نام فیلد معتبر "
                            "نیست")
                return H["StructArray"](fields, [[
                    {f: to_matlab(item[f]) for f in fields}
                    for item in v]])
            return H["CellArray"]([[to_matlab(x) for x in v]])
        if isinstance(v, bool):
            return H["logical_scalar"](v)
        if v is None:
            return H["empty_array"]()
        if isinstance(v, (int, float)):
            return np.array([[float(v)]])
        return v                      # str

    def to_python(v):
        if isinstance(v, H["StructArray"]):
            rows = []
            for row in v.data:
                for d in row:
                    rows.append({f: to_python(d[f]) for f in v.fields})
            return rows[0] if len(rows) == 1 else rows
        if isinstance(v, H["CellArray"]):
            if v.shape[0] == 1 or v.shape[1] == 1:
                return [to_python(x) for x in v.flat_column_major()] \
                    if v.shape[1] == 1 and v.shape[0] > 1 else \
                    [to_python(x) for x in v.data[0]] if v.data else []
            return [[to_python(x) for x in row] for row in v.data]
        if isinstance(v, H["StringArray"]):
            flat = [x for row in v.data for x in row]
            return flat[0] if len(flat) == 1 else flat
        if isinstance(v, str):
            return v
        a = H["as_array"](v)
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(
                "yamlwrite: این نوع مقدار به YAML بدل نمی‌شود")
        a = np.asarray(a)
        if a.size == 0:
            return None
        if a.dtype == bool:
            if a.size == 1:
                return bool(a.item())
            return [[bool(x) for x in row] for row in a.tolist()] \
                if min(a.shape) > 1 else [bool(x) for x in a.ravel()]
        a = a.astype(float)
        def num(x):
            return int(x) if np.isfinite(x) and x == int(x) \
                and abs(x) < 1e15 else float(x)
        if a.size == 1:
            return num(a.item())
        if min(a.shape) == 1:
            return [num(x) for x in a.ravel()]
        return [[num(x) for x in row] for row in a.tolist()]

    # ---------------- YAML emitter ----------------
    _PLAIN = _re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_ ./-]*$")

    def fmt_scalar(v):
        if v is None:
            return "null"
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, int):
            return str(v)
        if isinstance(v, float):
            if np.isposinf(v):
                return ".inf"
            if np.isneginf(v):
                return "-.inf"
            if np.isnan(v):
                return ".nan"
            return repr(v)
        s = str(v)
        if _PLAIN.match(s) and s.lower() not in (
                "true", "false", "null", "yes", "no", "on", "off") \
                and not _re.fullmatch(r"[-+]?[\d.]+([eE][-+]?\d+)?", s):
            return s
        return _json.dumps(s, ensure_ascii=False)

    def emit(v, indent):
        pad = " " * indent
        if isinstance(v, dict):
            if not v:
                return [pad + "{}"]
            lines = []
            for key, val in v.items():
                if isinstance(val, (dict, list)) and val:
                    lines.append(f"{pad}{key}:")
                    lines += emit(val, indent + 2)
                elif isinstance(val, dict):
                    lines.append(f"{pad}{key}: {{}}")
                elif isinstance(val, list):
                    lines.append(f"{pad}{key}: []")
                else:
                    lines.append(f"{pad}{key}: {fmt_scalar(val)}")
            return lines
        if isinstance(v, list):
            if not v:
                return [pad + "[]"]
            lines = []
            for item in v:
                if isinstance(item, (dict, list)) and item:
                    sub = emit(item, indent + 2)
                    lines.append(pad + "- " + sub[0][indent + 2:])
                    lines += sub[1:]
                elif isinstance(item, dict):
                    lines.append(pad + "- {}")
                elif isinstance(item, list):
                    lines.append(pad + "- []")
                else:
                    lines.append(f"{pad}- {fmt_scalar(item)}")
            return lines
        return [pad + fmt_scalar(v)]

    # ---------------- builtins ----------------
    def path_of(fname, v):
        p = H["text_of"](v)
        if p is None or not p.strip():
            raise EvalError(f"{fname}: مسیر فایل رشتهٔ ناتهی است")
        return p

    def yamlread(it, a):
        if len(a) != 1:
            raise EvalError(
                "yamlread یک ورودی می‌خواهد: S = yamlread(path)")
        path = path_of("yamlread", a[0])
        try:
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
        except OSError as e:
            raise EvalError(
                f"yamlread: فایل خوانده نشد: {path} ({e.strerror})")
        return to_matlab(parse_yaml(text))

    def yamlwrite(it, a):
        if len(a) != 2:
            raise EvalError(
                "yamlwrite دو ورودی می‌خواهد: "
                "n = yamlwrite(path, value)")
        path = path_of("yamlwrite", a[0])
        text = "\n".join(emit(to_python(a[1]), 0)) + "\n"
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        except OSError as e:
            raise EvalError(
                f"yamlwrite: فایل نوشته نشد: {path} ({e.strerror})")
        return np.array([[float(len(text.encode("utf-8")))]])

    return {
        "yamlread": (yamlread,
            "S = yamlread(path)\n"
            "خواندن YAML پایه: نگاشت و دنبالهٔ بلوکی با تورفتگی، "
            "مجموعهٔ درون‌خطی [..] و {..}، رشتهٔ نقل‌قولی و ساده، "
            "عدد، true و false و null و توضیح # پشتیبانی می‌شود؛ "
            "لنگر و برچسب و بلوک‌اسکالر با خطای روشن رد می‌شود، نه "
            "با خوانش غلط. نگاشت struct می‌شود (کلیدها نام فیلد "
            "معتبر می‌خواهند)، دنبالهٔ عددی بردار سطری، دنبالهٔ "
            "نگاشت‌های هم‌فیلد struct array و بقیه سلول سطری؛ null "
            "ماتریس تهی و true/false منطقی است.\n"
            "مثال: S = struct('a', 1); n = yamlwrite("
            "'tmp_yaml.yml', S); T = yamlread('tmp_yaml.yml')",
            (1, 1), "فایل و زمان"),
        "yamlwrite": (yamlwrite,
            "n = yamlwrite(path, value)\n"
            "نوشتن YAML پایه، وارون yamlread: struct اسکالر نگاشت، "
            "struct array دنبالهٔ نگاشت، سلول دنباله، بردار عددی "
            "دنبالهٔ عدد و ماتریس دنبالهٔ دنباله می‌شود؛ char و "
            "منطقی و تهی (null) نیز نوشته می‌شود و رشته‌ای که ساده "
            "خوانده نمی‌شود نقل‌قول می‌گیرد. n شمار بایت نوشته‌شده "
            "است و خواندن دوباره با yamlread همان ساختار را "
            "برمی‌گرداند.\n"
            "مثال: n = yamlwrite('tmp_yaml.yml', "
            "struct('a', 1, 'b', [1 2]))",
            (2, 1), "فایل و زمان"),
    }
