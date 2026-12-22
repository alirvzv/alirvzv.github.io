"""Phase 591: yaml2 -- full-featured YAML encode/decode.

Stronger than the core yamlencode/yamldecode and phase 228: anchors
and aliases, merge keys (<<), literal and folded block scalars with
chomping and indent indicators, multi-document streams, explicit
tags (!!str/!!int/!!float/!!bool/!!null), flow collections spanning
lines, quoted scalars with escapes, YAML 1.1 booleans, hex/octal
integers, .inf/.nan, timestamps as datenum, duplicate-key errors,
and a writer that quotes only when plain style would change the
value.  Modes: 'decode' text, 'read' file, 'encode' value,
'write' file.  The info struct reports document and anchor counts.
"""
import datetime as _dt
import json
import re


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StringArray = H["StringArray"]
    TableArray = H["TableArray"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    FNAME = "yaml2"

    def num(x):
        return np.array([[float(x)]])

    # ---------------- scalar typing ----------------
    _INT_RE = re.compile(r"^[+-]?\d[\d_]*$")
    _FLOAT_RE = re.compile(
        r"^[+-]?(?:\d[\d_]*)?\.\d*(?:[eE][+-]?\d+)?$"
        r"|^[+-]?\d[\d_]*(?:\.\d*)?[eE][+-]?\d+$")
    _DATE_RE = re.compile(
        r"^(\d{4})-(\d{2})-(\d{2})"
        r"(?:[Tt ](\d{2}):(\d{2}):(\d{2}))?$")

    def type_scalar(text, tag, lineno):
        t = text.strip()
        if tag:
            if tag == "str":
                return t
            if tag == "int":
                v = parse_int(t)
                if v is None:
                    raise EvalError(f"{FNAME}: خط {lineno}: "
                                    f"!!int نامعتبر {t!r}")
                return v
            if tag == "float":
                v = parse_float(t)
                if v is None:
                    raise EvalError(f"{FNAME}: خط {lineno}: "
                                    f"!!float نامعتبر {t!r}")
                return v
            if tag == "bool":
                if t.lower() in ("true", "yes", "on"):
                    return True
                if t.lower() in ("false", "no", "off"):
                    return False
                raise EvalError(f"{FNAME}: خط {lineno}: !!bool "
                                f"نامعتبر {t!r}")
            if tag == "null":
                return None
            raise EvalError(f"{FNAME}: خط {lineno}: برچسب !!{tag} "
                            "پشتیبانی نمی‌شود")
        low = t.lower()
        if t in ("", "~") or low == "null":
            return None
        if low in ("true", "yes", "on"):
            return True
        if low in ("false", "no", "off"):
            return False
        if low in (".inf", "+.inf"):
            return float("inf")
        if low == "-.inf":
            return float("-inf")
        if low == ".nan":
            return float("nan")
        v = parse_int(t)
        if v is not None:
            return v
        v = parse_float(t)
        if v is not None:
            return v
        m = _DATE_RE.match(t)
        if m:
            y, mo, d = (int(m.group(k)) for k in (1, 2, 3))
            hh, mm, ss = (int(m.group(k) or 0) for k in (4, 5, 6))
            try:
                when = _dt.datetime(y, mo, d, hh, mm, ss)
            except ValueError:
                return t
            delta = when - _dt.datetime(1, 1, 1)
            return delta.days + 367 + delta.seconds / 86400.0
        return t

    def parse_int(t):
        s = t.replace("_", "")
        try:
            if re.fullmatch(r"[+-]?0x[0-9a-fA-F]+", s):
                return int(s, 16)
            if re.fullmatch(r"[+-]?0o[0-7]+", s):
                return int(s, 8)
            if _INT_RE.match(t):
                return int(s)
        except ValueError:
            return None
        return None

    def parse_float(t):
        if _FLOAT_RE.match(t):
            try:
                return float(t.replace("_", ""))
            except ValueError:
                return None
        return None

    # ---------------- parser ----------------
    class Parser:
        def __init__(self, text):
            self.raw = text.splitlines()
            self.anchors = {}
            self.renamed = []

        def error(self, lineno, msg):
            raise EvalError(f"{FNAME}: خط {lineno}: {msg}")

        @staticmethod
        def strip_comment(s):
            quote = None
            i = 0
            while i < len(s):
                ch = s[i]
                if quote == '"':
                    if ch == "\\":
                        i += 1
                    elif ch == '"':
                        quote = None
                elif quote == "'":
                    if ch == "'":
                        if i + 1 < len(s) and s[i + 1] == "'":
                            i += 1
                        else:
                            quote = None
                elif ch in "'\"":
                    quote = ch
                elif ch == "#" and (i == 0 or s[i - 1] in " \t"):
                    return s[:i].rstrip()
                i += 1
            return s.rstrip()

        def logical_lines(self, start, end):
            """[(lineno, indent, content)] for non-blank,
            non-comment lines in raw[start:end]."""
            out = []
            for idx in range(start, end):
                line = self.raw[idx]
                if "\t" in line[:len(line) - len(line.lstrip())]:
                    self.error(idx + 1, "تب در تورفتگی YAML "
                                        "مجاز نیست")
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                indent = len(line) - len(line.lstrip(" "))
                content = self.strip_comment(line[indent:])
                if content:
                    out.append([idx + 1, indent, content])
            return out

        def split_documents(self):
            docs, start = [], 0
            for i, line in enumerate(self.raw):
                s = line.strip()
                if s == "---" or s.startswith("--- "):
                    if i > start or docs:
                        docs.append((start, i))
                    start = i + 1
                    if s.startswith("--- "):
                        self.raw[i] = s[4:]
                        start = i
                elif s == "...":
                    docs.append((start, i))
                    start = i + 1
            docs.append((start, len(self.raw)))
            return [(a, b) for a, b in docs
                    if any(ln.strip() and not ln.strip()
                           .startswith("#")
                           for ln in self.raw[a:b])]

        def parse(self):
            values = []
            for a, b in self.split_documents():
                lines = self.logical_lines(a, b)
                if not lines:
                    continue
                value, pos = self.parse_block(lines, 0,
                                              lines[0][1])
                if pos < len(lines):
                    self.error(lines[pos][0],
                               "تورفتگی ناسازگار یا محتوای اضافه")
                values.append(value)
            return values

        def parse_block(self, lines, pos, indent):
            lineno, ind, content = lines[pos]
            if ind < indent:
                self.error(lineno, "تورفتگی کمتر از انتظار")
            if content == "-" or content.startswith("- "):
                return self.parse_sequence(lines, pos, ind)
            key = self.split_key(content, lineno)
            if key is not None:
                return self.parse_mapping(lines, pos, ind)
            # bare scalar / flow / block scalar document
            value, pos = self.parse_inline(lines, pos, content,
                                           ind)
            return value, pos + 1

        def split_key(self, content, lineno):
            """(key_text, rest) if content is 'key: rest' at flow
            depth zero, else None."""
            depth, quote, i = 0, None, 0
            while i < len(content):
                ch = content[i]
                if quote == '"':
                    if ch == "\\":
                        i += 1
                    elif ch == '"':
                        quote = None
                elif quote == "'":
                    if ch == "'":
                        quote = None
                elif ch in "'\"":
                    quote = ch
                elif ch in "[{":
                    depth += 1
                elif ch in "]}":
                    depth -= 1
                elif ch == ":" and depth == 0 and (
                        i + 1 == len(content)
                        or content[i + 1] == " "):
                    key = content[:i].strip()
                    if not key:
                        return None
                    return key, content[i + 1:].strip()
                i += 1
            return None

        def parse_key(self, key_text, lineno):
            if key_text.startswith(("'", '"')):
                return self.parse_quoted(key_text, lineno)
            if key_text == "<<":
                return "<<"
            return key_text

        def parse_mapping(self, lines, pos, indent):
            out, merges = {}, []
            while pos < len(lines):
                lineno, ind, content = lines[pos]
                if ind != indent:
                    break
                kv = self.split_key(content, lineno)
                if kv is None:
                    break
                key = self.parse_key(kv[0], lineno)
                rest = kv[1]
                if key == "<<":
                    value, pos = self.value_after(
                        lines, pos, rest, indent)
                    if isinstance(value, dict):
                        merges.append(value)
                    elif isinstance(value, list) and all(
                            isinstance(v, dict) for v in value):
                        merges.extend(value)
                    else:
                        self.error(lineno, "کلید ادغام << نگاشت "
                                           "یا فهرست نگاشت می‌خواهد")
                    continue
                if key in out:
                    self.error(lineno, f"کلید تکراری {key!r}")
                value, pos = self.value_after(lines, pos, rest,
                                              indent)
                out[key] = value
            merged = {}
            for m in reversed(merges):
                merged.update(m)
            merged.update(out)
            return merged, pos

        def parse_sequence(self, lines, pos, indent):
            out = []
            while pos < len(lines):
                lineno, ind, content = lines[pos]
                if ind != indent or not (content == "-"
                                         or content.startswith("- ")):
                    break
                rest = content[1:].strip()
                item_indent = indent + 2
                if not rest:
                    if pos + 1 < len(lines) \
                            and lines[pos + 1][1] > indent:
                        value, pos = self.parse_block(
                            lines, pos + 1, lines[pos + 1][1])
                    else:
                        value, pos = None, pos + 1
                    out.append(value)
                    continue
                # Inline start: rewrite this line at item_indent
                # and parse a block there; following lines of the
                # item share that indent.
                lines[pos] = [lineno, item_indent, rest]
                if self.split_key(rest, lineno) is not None:
                    value, pos = self.parse_mapping(
                        lines, pos, item_indent)
                elif rest == "-" or rest.startswith("- "):
                    value, pos = self.parse_sequence(
                        lines, pos, item_indent)
                else:
                    value, consumed = self.parse_inline(
                        lines, pos, rest, item_indent)
                    pos = consumed + 1
                    # plain-scalar continuation lines
                    if isinstance(value, str) and \
                            not rest.startswith(("'", '"', "[",
                                                 "{", "|", ">")):
                        parts = [value]
                        while pos < len(lines) \
                                and lines[pos][1] > indent:
                            parts.append(lines[pos][2])
                            pos += 1
                        if len(parts) > 1:
                            value = type_scalar(
                                " ".join(parts), None, lineno)
                out.append(value)
            return out, pos

        def value_after(self, lines, pos, rest, indent):
            """Value for 'key: rest' at lines[pos]; returns
            (value, next_pos)."""
            lineno = lines[pos][0]
            anchor, tag, rest = self.strip_anchor_tag(rest, lineno)
            if rest in ("|", ">") or re.fullmatch(
                    r"[|>][+-]?\d?|[|>]\d[+-]?", rest):
                value, next_pos = self.block_scalar(
                    lines, pos, rest, indent)
            elif rest == "":
                if pos + 1 < len(lines) \
                        and lines[pos + 1][1] > indent:
                    value, next_pos = self.parse_block(
                        lines, pos + 1, lines[pos + 1][1])
                elif pos + 1 < len(lines) \
                        and lines[pos + 1][1] == indent \
                        and (lines[pos + 1][2] == "-"
                             or lines[pos + 1][2]
                             .startswith("- ")):
                    # sequence at the same indent as its key
                    value, next_pos = self.parse_sequence(
                        lines, pos + 1, indent)
                else:
                    value, next_pos = None, pos + 1
            else:
                value, consumed = self.parse_inline(
                    lines, pos, rest, indent, tag)
                next_pos = consumed + 1
                if isinstance(value, str) and tag is None and \
                        not rest.startswith(("'", '"', "[", "{",
                                             "*", "&")):
                    parts = [value]
                    while next_pos < len(lines) \
                            and lines[next_pos][1] > indent:
                        parts.append(lines[next_pos][2])
                        next_pos += 1
                    if len(parts) > 1:
                        value = type_scalar(" ".join(parts), None,
                                            lineno)
            if anchor:
                self.anchors[anchor] = value
            return value, next_pos

        def strip_anchor_tag(self, rest, lineno):
            anchor = tag = None
            while True:
                m = re.match(r"^&([\w-]+)(?:\s+|$)", rest)
                if m:
                    anchor, rest = m.group(1), rest[m.end():] \
                        .strip()
                    continue
                m = re.match(r"^!!(\w+)(?:\s+|$)", rest)
                if m:
                    tag, rest = m.group(1), rest[m.end():].strip()
                    continue
                if rest.startswith("!"):
                    self.error(lineno, "برچسب سفارشی YAML "
                                       "پشتیبانی نمی‌شود")
                break
            return anchor, tag, rest

        def block_scalar(self, lines, pos, header, indent):
            lineno = lines[pos][0]
            style = header[0]
            chomp = "clip"
            explicit = None
            for ch in header[1:]:
                if ch == "-":
                    chomp = "strip"
                elif ch == "+":
                    chomp = "keep"
                elif ch.isdigit():
                    explicit = int(ch)
            # raw lines after the header line, until dedent
            body = []
            idx = lineno  # 0-based index of next raw line
            block_indent = None
            while idx < len(self.raw):
                raw = self.raw[idx]
                if raw.strip() == "":
                    body.append("")
                    idx += 1
                    continue
                ind = len(raw) - len(raw.lstrip(" "))
                if block_indent is None:
                    if ind <= indent:
                        break
                    block_indent = indent + explicit \
                        if explicit else ind
                if ind < block_indent:
                    break
                body.append(raw[block_indent:])
                idx += 1
            while body and body[-1] == "":
                body.pop()
                trailing = True
            else:
                trailing = False
            if style == "|":
                text = "\n".join(body)
            else:
                parts = []
                for i, ln in enumerate(body):
                    if ln == "":
                        parts.append("\n")
                    else:
                        if i and body[i - 1] != "" \
                                and not ln.startswith(" ") \
                                and not body[i - 1] \
                                .startswith(" "):
                            parts.append(" ")
                        elif i and body[i - 1] != "":
                            parts.append("\n")
                        parts.append(ln)
                text = "".join(parts)
            if chomp == "clip":
                text = text + "\n" if body else ""
            elif chomp == "keep":
                text = text + "\n" + ("\n" if trailing else "")
            # advance logical lines past consumed raw lines
            next_pos = pos + 1
            while next_pos < len(lines) \
                    and lines[next_pos][0] <= idx:
                next_pos += 1
            return text, next_pos

        def parse_inline(self, lines, pos, text, indent, tag=None):
            """Parse an inline value; may consume following lines
            for unbalanced flow collections.  Returns
            (value, last_consumed_pos)."""
            lineno = lines[pos][0]
            anchor, tag2, text = self.strip_anchor_tag(text, lineno)
            tag = tag or tag2
            if text.startswith("*"):
                name = text[1:].strip()
                if name not in self.anchors:
                    self.error(lineno, f"لنگر {name!r} تعریف "
                                       "نشده است")
                return self.anchors[name], pos
            if text.startswith(("[", "{")):
                joined, consumed = text, pos
                while not self.flow_balanced(joined):
                    consumed += 1
                    if consumed >= len(lines):
                        self.error(lineno, "مجموعهٔ جریانی ناتمام")
                    joined += " " + lines[consumed][2]
                value = self.parse_flow(joined, lineno)
                if anchor:
                    self.anchors[anchor] = value
                return value, consumed
            if text.startswith(("'", '"')):
                value = self.parse_quoted(text, lineno)
                if tag and tag != "str":
                    value = type_scalar(value, tag, lineno)
                if anchor:
                    self.anchors[anchor] = value
                return value, pos
            value = type_scalar(text, tag, lineno)
            if anchor:
                self.anchors[anchor] = value
            return value, pos

        @staticmethod
        def flow_balanced(s):
            depth, quote, i = 0, None, 0
            while i < len(s):
                ch = s[i]
                if quote == '"':
                    if ch == "\\":
                        i += 1
                    elif ch == '"':
                        quote = None
                elif quote == "'":
                    if ch == "'":
                        quote = None
                elif ch in "'\"":
                    quote = ch
                elif ch in "[{":
                    depth += 1
                elif ch in "]}":
                    depth -= 1
                i += 1
            return depth <= 0 and quote is None

        def parse_quoted(self, text, lineno):
            text = text.strip()
            if text.startswith("'"):
                if len(text) < 2 or not text.endswith("'"):
                    self.error(lineno, "رشتهٔ تک‌نقل‌قولی ناتمام")
                return text[1:-1].replace("''", "'")
            try:
                return json.loads(text)
            except ValueError:
                self.error(lineno, "رشتهٔ دونقل‌قولی نامعتبر")

        def parse_flow(self, text, lineno):
            self._flow_text, self._flow_i = text, 0
            value = self.flow_value(lineno)
            self.flow_ws()
            if self._flow_i != len(text):
                self.error(lineno, "محتوای اضافه پس از مجموعهٔ "
                                   "جریانی")
            return value

        def flow_ws(self):
            while self._flow_i < len(self._flow_text) \
                    and self._flow_text[self._flow_i] in " \t":
                self._flow_i += 1

        def flow_value(self, lineno, map_key=False):
            self.flow_ws()
            s, i = self._flow_text, self._flow_i
            if i >= len(s):
                self.error(lineno, "مقدار جریانی گمشده")
            ch = s[i]
            if ch == "[":
                self._flow_i += 1
                out = []
                self.flow_ws()
                if self._flow_i < len(s) \
                        and s[self._flow_i] == "]":
                    self._flow_i += 1
                    return out
                while True:
                    out.append(self.flow_value(lineno))
                    self.flow_ws()
                    if self._flow_i < len(s) \
                            and s[self._flow_i] == ",":
                        self._flow_i += 1
                        continue
                    if self._flow_i < len(s) \
                            and s[self._flow_i] == "]":
                        self._flow_i += 1
                        return out
                    self.error(lineno, "در فهرست جریانی , یا ] "
                                       "انتظار می‌رفت")
            if ch == "{":
                self._flow_i += 1
                out = {}
                self.flow_ws()
                if self._flow_i < len(s) \
                        and s[self._flow_i] == "}":
                    self._flow_i += 1
                    return out
                while True:
                    key = self.flow_value(lineno, map_key=True)
                    self.flow_ws()
                    if self._flow_i >= len(s) \
                            or s[self._flow_i] != ":":
                        self.error(lineno, "در نگاشت جریانی : "
                                           "انتظار می‌رفت")
                    self._flow_i += 1
                    value = self.flow_value(lineno)
                    if not isinstance(key, (str, int, float, bool)):
                        self.error(lineno, "کلید نگاشت جریانی "
                                           "اسکالر است")
                    out[str(key)] = value
                    self.flow_ws()
                    if self._flow_i < len(s) \
                            and s[self._flow_i] == ",":
                        self._flow_i += 1
                        continue
                    if self._flow_i < len(s) \
                            and s[self._flow_i] == "}":
                        self._flow_i += 1
                        return out
                    self.error(lineno, "در نگاشت جریانی , یا } "
                                       "انتظار می‌رفت")
            if ch in "'\"":
                j = i + 1
                while j < len(s):
                    if ch == '"' and s[j] == "\\":
                        j += 1
                    elif s[j] == ch:
                        if ch == "'" and j + 1 < len(s) \
                                and s[j + 1] == "'":
                            j += 1
                        else:
                            break
                    j += 1
                if j >= len(s):
                    self.error(lineno, "رشتهٔ جریانی ناتمام")
                self._flow_i = j + 1
                return self.parse_quoted(s[i:j + 1], lineno)
            if ch == "*":
                m = re.match(r"\*([\w-]+)", s[i:])
                name = m.group(1)
                if name not in self.anchors:
                    self.error(lineno, f"لنگر {name!r} تعریف "
                                       "نشده است")
                self._flow_i += m.end()
                return self.anchors[name]
            if ch == "&":
                m = re.match(r"&([\w-]+)\s+", s[i:])
                if not m:
                    self.error(lineno, "لنگر جریانی نامعتبر")
                self._flow_i += m.end()
                value = self.flow_value(lineno)
                self.anchors[m.group(1)] = value
                return value
            j = i
            while j < len(s) and s[j] not in ",]}:":
                j += 1
            # 'key: value' inside flow seq is a one-pair mapping
            if not map_key and j < len(s) and s[j] == ":" and (
                    j + 1 >= len(s) or s[j + 1] in " ,]}"):
                key = s[i:j].strip()
                self._flow_i = j + 1
                return {key: self.flow_value(lineno)}
            self._flow_i = j
            return type_scalar(s[i:j].strip(), None, lineno)

    # ---------------- conversion to MATLAB values ----------------
    def valid_field(key, taken, renamed):
        name = re.sub(r"[^A-Za-z0-9_]", "_", str(key))
        if not name or not name[0].isalpha():
            name = "x" + name
        name = name[:63]
        base, k = name, 1
        while name in taken:
            k += 1
            name = f"{base}_{k}"
        if name != str(key):
            renamed.append(f"{key} -> {name}")
        taken.add(name)
        return name

    def convert(v, renamed):
        if v is None:
            return H["empty_array"]()
        if isinstance(v, bool):
            return H["logical_scalar"](v)
        if isinstance(v, (int, float)):
            return num(v)
        if isinstance(v, str):
            return v
        if isinstance(v, dict):
            taken, fields, data = set(), [], {}
            for k, val in v.items():
                f = valid_field(k, taken, renamed)
                fields.append(f)
                data[f] = convert(val, renamed)
            return StructArray(fields, [[data]])
        if isinstance(v, list):
            if not v:
                return H["empty_array"]()
            if all(isinstance(x, (int, float))
                   and not isinstance(x, bool) for x in v):
                return np.array([[float(x) for x in v]])
            if all(isinstance(x, bool) for x in v):
                return np.array([v], dtype=bool)
            if all(isinstance(x, dict) for x in v) and len(
                    {tuple(x) for x in v}) == 1:
                taken, fields = set(), []
                for k in v[0]:
                    fields.append(valid_field(k, taken, renamed))
                rows = [{f: convert(d[k], renamed)
                         for f, k in zip(fields, d)} for d in v]
                return StructArray(fields, [rows])
            return CellArray([[convert(x, renamed) for x in v]])
        raise EvalError(f"{FNAME}: مقدار YAML ناشناخته")

    # ---------------- encoder ----------------
    def plain_safe(s):
        if s == "" or s != s.strip():
            return False
        if s.lower() in ("true", "false", "yes", "no", "on",
                         "off", "null", "~", ".inf", "-.inf",
                         ".nan"):
            return False
        if parse_int(s) is not None or parse_float(s) is not None:
            return False
        if _DATE_RE.match(s):
            return False
        if s[0] in "!&*[]{},#|>@`\"'%":
            return False
        if s[0] in "-?:" and (len(s) == 1 or s[1] == " "):
            return False
        if ": " in s or s.endswith(":") or " #" in s:
            return False
        if any(ord(c) < 32 for c in s):
            return False
        return True

    def scalar_text(v):
        if v is None:
            return "null"
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, float):
            if v != v:
                return ".nan"
            if v == float("inf"):
                return ".inf"
            if v == float("-inf"):
                return "-.inf"
            return str(int(v)) if v == int(v) and abs(v) < 1e15 \
                else repr(v)
        s = str(v)
        return s if plain_safe(s) else json.dumps(
            s, ensure_ascii=False)

    def to_python(v):
        kind = type(v).__name__
        if isinstance(v, str):
            return v
        if type(v) is np.ndarray:
            if v.size == 0:
                return None
            if v.size == 1 and v.ndim <= 2:
                x = v.item()
                if np.iscomplexobj(v):
                    raise EvalError(f"{FNAME}: عدد مختلط YAML "
                                    "نمی‌شود")
                return bool(x) if v.dtype == bool else float(x)
            if v.ndim == 2 and v.shape[0] == 1:
                return [bool(x) if v.dtype == bool else float(x)
                        for x in v.ravel()]
            return [to_python(v[i]) for i in range(v.shape[0])]
        if isinstance(v, StringArray):
            if v.size == 1:
                return v.data[0][0]
            return [list(row) for row in v.data] \
                if v.shape[0] > 1 else list(v.data[0])
        if isinstance(v, StructArray):
            def one(d):
                return {f: to_python(d[f]) for f in v.fields}
            if v.size == 1:
                return one(v.data[0][0])
            return [one(d) for d in v.flat_column_major()]
        if isinstance(v, CellArray):
            if v.shape[0] == 1:
                return [to_python(x) for x in v.data[0]]
            return [[to_python(x) for x in row] for row in v.data]
        if isinstance(v, TableArray):
            records = []
            for i in range(v.height):
                rec = {}
                for name, col in zip(v.names, v.cols):
                    if type(col) is np.ndarray:
                        rec[name] = bool(col[i, 0]) \
                            if col.dtype == bool \
                            else float(col[i, 0])
                    elif isinstance(col, StringArray):
                        rec[name] = col.data[i][0]
                    elif isinstance(col, CellArray):
                        rec[name] = to_python(col.data[i][0])
                    else:
                        raise EvalError(
                            f"{FNAME}: ستون {name} YAML نمی‌شود")
                records.append(rec)
            return records
        raise EvalError(f"{FNAME}: مقدار از نوع {kind} YAML "
                        "نمی‌شود")

    def emit(v, indent):
        pad = "  " * indent
        if isinstance(v, dict):
            if not v:
                return ["{}"]
            lines = []
            for k, val in v.items():
                key = scalar_text(str(k))
                if isinstance(val, (dict, list)) and val:
                    lines.append(f"{pad}{key}:")
                    lines.extend(emit(val, indent + 1))
                elif isinstance(val, str) and "\n" in val:
                    lines.append(f"{pad}{key}: |-")
                    for ln in val.rstrip("\n").split("\n"):
                        lines.append(pad + "  " + ln if ln else "")
                else:
                    lines.append(f"{pad}{key}: "
                                 f"{flow_text(val)}")
            return lines
        if isinstance(v, list):
            if not v:
                return ["[]"]
            if all(not isinstance(x, (dict, list)) for x in v):
                return [pad + "- " + scalar_text(x) for x in v]
            lines = []
            for x in v:
                if isinstance(x, dict) and x:
                    sub = emit(x, indent + 1)
                    lines.append(pad + "- " + sub[0].strip())
                    lines.extend(sub[1:])
                elif isinstance(x, list):
                    lines.append(pad + "-")
                    lines.extend(emit(x, indent + 1))
                else:
                    lines.append(pad + "- " + scalar_text(x))
            return lines
        return [pad + scalar_text(v)]

    def flow_text(v):
        if isinstance(v, dict):
            return "{" + ", ".join(
                f"{scalar_text(str(k))}: {flow_text(val)}"
                for k, val in v.items()) + "}"
        if isinstance(v, list):
            return "[" + ", ".join(flow_text(x) for x in v) + "]"
        return scalar_text(v)

    def make_info(mode, documents, anchors, renamed, byte_count):
        fields = ["mode", "documents", "anchors", "renamedKeys",
                  "bytes"]
        return StructArray(fields, [[{
            "mode": mode, "documents": num(documents),
            "anchors": num(anchors),
            "renamedKeys": CellArray([list(renamed)]),
            "bytes": num(byte_count)}]])

    def yaml2(it, a):
        if len(a) < 2 or text_of(a[0]) is None or \
                text_of(a[0]).lower() not in (
                    "decode", "read", "encode", "write"):
            raise EvalError(
                f"{FNAME} حالت می‌خواهد: yaml2('decode', text) یا "
                "yaml2('read', path) یا yaml2('encode', value) یا "
                "yaml2('write', path, value)")
        mode = text_of(a[0]).lower()
        if mode in ("decode", "read"):
            if mode == "decode":
                text = text_of(a[1])
                if text is None:
                    raise EvalError(f"{FNAME}: decode متن YAML "
                                    "می‌خواهد")
            else:
                path = text_of(a[1])
                if path is None:
                    raise EvalError(f"{FNAME}: read نام فایل "
                                    "می‌خواهد")
                try:
                    with open(path, encoding="utf-8") as fh:
                        text = fh.read()
                except OSError as e:
                    raise EvalError(f"{FNAME}: فایل خوانده نشد: "
                                    f"{path} ({e.strerror or e})") \
                        from None
            parser = Parser(text)
            docs = parser.parse()
            if not docs:
                raise EvalError(f"{FNAME}: سند YAML تهی است")
            renamed = []
            if len(docs) == 1:
                value = convert(docs[0], renamed)
            else:
                value = CellArray(
                    [[convert(d, renamed) for d in docs]])
            info = make_info(mode, len(docs), len(parser.anchors),
                             renamed, len(text.encode()))
            return H["multi_out"](it, [value, info])
        if mode == "encode":
            data = to_python(a[1])
            text = "\n".join(emit(data, 0)) + "\n"
            info = make_info(mode, 1, 0, [], len(text.encode()))
            return H["multi_out"](it, [text, info])
        # write
        if len(a) < 3 or text_of(a[1]) is None:
            raise EvalError(f"{FNAME}: write نام فایل و مقدار "
                            "می‌خواهد")
        path = text_of(a[1])
        text = "\n".join(emit(to_python(a[2]), 0)) + "\n"
        try:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(text)
        except OSError as e:
            raise EvalError(f"{FNAME}: فایل نوشته نشد: {path} "
                            f"({e.strerror or e})") from None
        info = make_info(mode, 1, 0, [], len(text.encode()))
        return H["multi_out"](it, [num(len(text.encode())), info])

    help_text = (
        "[S, info] = yaml2('decode', text) | yaml2('read', path) | "
        "yaml2('encode', value) | yaml2('write', path, value)\n"
        "YAML کامل، قوی‌تر از yamlencode و yamldecode هسته: لنگر "
        "و alias، کلید ادغام <<، بلوک‌اسکالر literal و folded با "
        "chomping و نشان تورفتگی، جریان چندسندی، برچسب‌های "
        "!!str و !!int و !!float و !!bool و !!null، مجموعهٔ جریانی "
        "چندسطری، بولین‌های YAML 1.1، عدد صحیح هگز و اکتال، "
        ".inf و .nan و timestamp به‌صورت datenum؛ کلید تکراری "
        "خطاست. نگاشت struct، دنبالهٔ عددی بردار سطری، دنبالهٔ "
        "نگاشت هم‌کلید struct array و چند سند سلول می‌شود. "
        "نویسنده فقط وقتی نقل‌قول می‌گذارد که سبک ساده مقدار را "
        "عوض کند و رشتهٔ چندسطری را بلوک literal می‌نویسد.\n"
        "مثال: S = yaml2('decode', sprintf('a: &x 1\\nb: *x\\n"
        "c: [1, 2]\\n')); t = yaml2('encode', S)")
    return {FNAME: (yaml2, help_text, (-1, 2), "فایل و زمان")}
