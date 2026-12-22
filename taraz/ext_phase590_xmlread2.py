"""Phase 590: xmlread2 -- XML reader with namespaces and XPath.

Stronger than the core xmlread (plain DOM): three modes.  'struct'
converts to typed MATLAB values like readstruct -- attributes and
children become fields, repeated children group into struct arrays
or numeric rows, leaf text is typed (number, logical, numeric
vector/matrix), namespace prefixes are stripped to local names and
reported.  'dom' returns Name/Attributes/Text/Children with the
namespace URI kept.  'xpath' evaluates a practical XPath subset:
child steps, // descendant steps, * wildcards, [@attr='value'] and
[position] predicates, and final @attr or text() steps.  DTD entity
definitions are refused (no XXE), comments and processing
instructions are counted in the info struct.
"""
import os
import re
import xml.etree.ElementTree as ET


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    FNAME = "xmlread2"
    OPTS = ["Mode", "XPath"]
    _NUM = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"

    def num(x):
        return np.array([[float(x)]])

    def split_tag(tag):
        if tag.startswith("{"):
            uri, _, local = tag[1:].partition("}")
            return uri, local
        return "", tag

    def valid_field(key, taken):
        name = re.sub(r"[^A-Za-z0-9_]", "_", str(key))
        if not name or not name[0].isalpha():
            name = "x" + name
        name = name[:63]
        base, k = name, 1
        while name in taken:
            k += 1
            name = f"{base}_{k}"
        taken.add(name)
        return name

    def typed(text):
        t = (text or "").strip()
        if not t:
            return H["empty_array"]()
        if t.lower() in ("true", "false"):
            return H["logical_scalar"](t.lower() == "true")
        if re.fullmatch(_NUM, t):
            return num(float(t))
        if t in ("Inf", "-Inf", "NaN"):
            return num(float(t.replace("Inf", "inf")))
        rows = [r.replace(",", " ").split() for r in t.split(";")]
        if all(r and all(re.fullmatch(_NUM, x) for x in r)
               for r in rows) and len({len(r) for r in rows}) == 1 \
                and (len(rows) > 1 or len(rows[0]) > 1):
            return np.array([[float(x) for x in r] for r in rows])
        return t

    def group(values):
        if len(values) == 1:
            return values[0]
        if all(isinstance(v, StructArray) and v.size == 1
               for v in values) and len(
                {tuple(v.fields) for v in values}) == 1:
            return StructArray(values[0].fields,
                               [[v.data[0][0] for v in values]])
        if all(type(v) is np.ndarray and v.size == 1
               and v.dtype != bool for v in values):
            return np.array([[float(v[0, 0]) for v in values]])
        if all(isinstance(v, str) for v in values):
            return CellArray([list(values)])
        return CellArray([list(values)])

    def to_struct(elem):
        children = list(elem)
        text = (elem.text or "").strip()
        tails = " ".join((c.tail or "").strip() for c in children
                         if (c.tail or "").strip())
        text = (text + " " + tails).strip()
        if not children and not elem.attrib:
            return typed(text)
        taken, fields, data = set(), [], {}

        def put(field, value):
            f = valid_field(field, taken)
            fields.append(f)
            data[f] = value

        for key, val in elem.attrib.items():
            put(split_tag(key)[1], typed(val))
        order = []
        for child in children:
            local = split_tag(child.tag)[1]
            if local not in order:
                order.append(local)
        for local in order:
            put(local, group([to_struct(c) for c in children
                              if split_tag(c.tag)[1] == local]))
        if text:
            put("Text", typed(text))
        return StructArray(fields, [[data]])

    def to_dom(elem):
        uri, local = split_tag(elem.tag)
        taken, afields, adata = set(), [], {}
        for key, val in elem.attrib.items():
            f = valid_field(split_tag(key)[1], taken)
            afields.append(f)
            adata[f] = val
        kids = [to_dom(c) for c in elem]
        fields = ["Name", "Namespace", "Attributes", "Text",
                  "Children"]
        return StructArray(fields, [[{
            "Name": local, "Namespace": uri,
            "Attributes": StructArray(afields, [[adata]]),
            "Text": (elem.text or "").strip(),
            "Children": CellArray([kids]) if kids
            else CellArray([[]])}]])

    # ---------------- XPath subset ----------------
    _STEP_RE = re.compile(
        r"^(?P<axis>//|/)?(?P<name>\*|@[\w.-]+|text\(\)|[\w.-]+)"
        r"(?P<preds>(?:\[[^\]]*\])*)$")
    _PRED_ATTR = re.compile(
        r"^\[@([\w.-]+)\s*=\s*(?:'([^']*)'|\"([^\"]*)\")\]$")
    _PRED_POS = re.compile(r"^\[(\d+)\]$")
    _PRED_HAS = re.compile(r"^\[@([\w.-]+)\]$")

    def parse_xpath(expr):
        if not expr.strip():
            raise EvalError(f"{FNAME}: XPath تهی است")
        steps, i, n = [], 0, len(expr)
        while i < n:
            if expr.startswith("//", i):
                axis, i = "descendant", i + 2
            elif expr[i] == "/":
                axis, i = "child", i + 1
            elif i == 0:
                axis = "child"
            else:
                raise EvalError(f"{FNAME}: XPath نامعتبر نزدیک "
                                f"{expr[i:]!r}")
            j, depth, quote = i, 0, None
            while j < n:
                ch = expr[j]
                if quote:
                    if ch == quote:
                        quote = None
                elif ch in "'\"":
                    quote = ch
                elif ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                elif ch == "/" and depth == 0:
                    break
                j += 1
            raw = expr[i:j]
            i = j
            m = re.match(r"^(\*|@[\w.-]+|text\(\)|[\w.-]+)"
                         r"((?:\[[^\]]*\])*)$", raw)
            if not m:
                raise EvalError(f"{FNAME}: گام XPath نامعتبر "
                                f"{raw!r}")
            preds = []
            for p in re.findall(r"\[[^\]]*\]", m.group(2)):
                ma = _PRED_ATTR.match(p)
                mp = _PRED_POS.match(p)
                mh = _PRED_HAS.match(p)
                if ma:
                    preds.append(("attr", ma.group(1),
                                  ma.group(2) if ma.group(2)
                                  is not None else ma.group(3)))
                elif mp:
                    preds.append(("pos", int(mp.group(1))))
                elif mh:
                    preds.append(("has", mh.group(1)))
                else:
                    raise EvalError(
                        f"{FNAME}: شرط XPath {p!r} پشتیبانی "
                        "نمی‌شود؛ [@a='v'] و [@a] و [n] هست")
            steps.append((axis, m.group(1), preds))
        return steps

    def attr_value(elem, name):
        for key, val in elem.attrib.items():
            if split_tag(key)[1] == name:
                return val
        return None

    def run_xpath(root, expr):
        steps = parse_xpath(expr)
        # A leading /name step addresses the root element itself.
        current = [root]
        for si, (axis, name, preds) in enumerate(steps):
            if name.startswith("@") or name == "text()":
                if si != len(steps) - 1:
                    raise EvalError(f"{FNAME}: {name} فقط گام "
                                    "پایانی XPath است")
                if name == "text()":
                    return [typed("".join(e.itertext()).strip())
                            for e in current], "text"
                return [typed(attr_value(e, name[1:]) or "")
                        for e in current
                        if attr_value(e, name[1:]) is not None], \
                    "attribute"
            nxt = []
            for elem in current:
                if si == 0 and axis == "child":
                    pool = [elem] if (
                        name == "*"
                        or split_tag(elem.tag)[1] == name) else []
                elif axis == "descendant":
                    pool = [e for e in elem.iter()
                            if e is not elem and (
                                name == "*"
                                or split_tag(e.tag)[1] == name)]
                else:
                    pool = [c for c in elem
                            if name == "*"
                            or split_tag(c.tag)[1] == name]
                for pred in preds:
                    if pred[0] == "attr":
                        pool = [e for e in pool
                                if attr_value(e, pred[1])
                                == pred[2]]
                    elif pred[0] == "has":
                        pool = [e for e in pool
                                if attr_value(e, pred[1])
                                is not None]
                    else:
                        k = pred[1]
                        pool = [pool[k - 1]] if 1 <= k <= len(pool) \
                            else []
                nxt.extend(pool)
            # de-duplicate, keep document order
            seen, current = set(), []
            for e in nxt:
                if id(e) not in seen:
                    seen.add(id(e))
                    current.append(e)
        return [to_struct(e) for e in current], "element"

    def xmlread2(it, a):
        if not a or text_of(a[0]) is None:
            raise EvalError(
                f"{FNAME} نام فایل یا متن XML می‌خواهد: "
                "S = xmlread2('data.xml')")
        source = text_of(a[0])
        opts = H["name_value"](FNAME, a[1:], OPTS)
        mode = (text_of(opts.get("Mode", "struct")) or "").lower()
        if mode not in ("struct", "dom", "xpath"):
            raise EvalError(f"{FNAME}: Mode یکی از 'struct' و "
                            "'dom' و 'xpath' است")
        xpath = text_of(opts["XPath"]) if "XPath" in opts else None
        if mode == "xpath" and xpath is None:
            raise EvalError(f"{FNAME}: حالت xpath گزینهٔ XPath "
                            "می‌خواهد")
        if xpath is not None:
            mode = "xpath"

        if source.lstrip().startswith("<"):
            text, origin = source, "text"
        else:
            try:
                with open(source, encoding="utf-8") as fh:
                    text = fh.read()
            except OSError as e:
                raise EvalError(f"{FNAME}: فایل خوانده نشد: "
                                f"{source} ({e.strerror or e})") \
                    from None
            origin = source
        if "<!ENTITY" in text:
            raise EvalError(f"{FNAME}: تعریف ENTITY در XML "
                            "پشتیبانی نمی‌شود (ایمنی XXE)")
        comments = text.count("<!--")
        parser = ET.XMLParser(target=ET.TreeBuilder(
            insert_comments=False, insert_pis=False))
        try:
            root = ET.fromstring(text, parser=parser)
        except ET.ParseError as e:
            raise EvalError(f"{FNAME}: XML نامعتبر است ({e})") \
                from None

        elements = list(root.iter())
        namespaces = sorted({split_tag(e.tag)[0]
                             for e in elements} - {""})

        def depth(e):
            kids = list(e)
            return 1 + max((depth(c) for c in kids), default=0)

        if mode == "struct":
            value = to_struct(root)
            # Wrap with the root name, like readstruct, unless the
            # root itself is a bare scalar.
            if isinstance(value, StructArray):
                field = valid_field(split_tag(root.tag)[1], set())
                value = StructArray([field], [[{field: value}]])
            match_count = 1
        elif mode == "dom":
            value = to_dom(root)
            match_count = 1
        else:
            results, _kind = run_xpath(root, xpath)
            match_count = len(results)
            if not results:
                value = H["empty_array"]()
            elif len(results) == 1:
                value = results[0]
            else:
                value = group(results)

        fields = ["source", "mode", "root", "elements", "depth",
                  "attributes", "namespaces", "comments",
                  "matches"]
        info = StructArray(fields, [[{
            "source": origin, "mode": mode,
            "root": split_tag(root.tag)[1],
            "elements": num(len(elements)),
            "depth": num(depth(root)),
            "attributes": num(sum(len(e.attrib)
                                  for e in elements)),
            "namespaces": CellArray([namespaces]),
            "comments": num(comments),
            "matches": num(match_count)}]])
        return H["multi_out"](it, [value, info])

    help_text = (
        "[S, info] = xmlread2(path, 'Mode', 'struct', ...)\n"
        "خواندن XML، قوی‌تر از xmlread هسته: حالت struct مقدار "
        "تایپ‌دار می‌سازد (ویژگی و فرزند فیلد می‌شوند، فرزند "
        "تکراری struct array یا بردار عددی، متن برگ عدد و منطقی و "
        "ماتریس عددی شناخته می‌شود و پیشوند فضای نام به نام محلی "
        "فرو می‌نشیند)؛ حالت dom درخت Name و Namespace و "
        "Attributes و Text و Children است؛ حالت xpath زیرمجموعهٔ "
        "عملی XPath را اجرا می‌کند: گام فرزند و // نواده و * و "
        "شرط [@a='v'] و [@a] و [n] و گام پایانی @attr و text(). "
        "تعریف ENTITY برای ایمنی رد می‌شود و info شمار عنصر و "
        "عمق و فضای نام‌ها و تطابق‌ها را گزارش می‌کند.\n"
        "مثال: S = xmlread2('<root><item id=\"1\">10</item>"
        "<item id=\"2\">20</item></root>', 'XPath', "
        "'/root/item[@id=''2'']')")
    return {FNAME: (xmlread2, help_text, (-1, 2), "فایل و زمان")}
