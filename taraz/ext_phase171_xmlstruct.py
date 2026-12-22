"""Phase 171: xml2struct / struct2xml.

Note: xmlread/xmlwrite already exist in the core (see
.builtins-existing.txt), so this phase adds the nested-struct
conversion pair instead of redefining them: an XML tree becomes a
nested struct (child tags are fields, attributes live in an
'Attributes' struct, mixed text in 'Text', numeric text becomes a
double) and struct2xml is its inverse.
"""
import os
import re
import xml.etree.ElementTree as ET

_TAG_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\-]*$")


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    text_of = H["text_of"]

    def field_name(tag):
        # Strip namespace, then make a legal MATLAB field name.
        tag = tag.rsplit("}", 1)[-1]
        name = re.sub(r"[^A-Za-z0-9_]", "_", tag)
        if not name or name[0].isdigit():
            name = "x" + name
        return name[:63]

    def text_value(text):
        t = text.strip()
        try:
            return np.array([[float(t)]])
        except ValueError:
            pass
        parts = t.split()
        if len(parts) > 1:
            try:
                return np.array([[float(p) for p in parts]])
            except ValueError:
                pass
        return t

    def elem_to_value(elem):
        children = list(elem)
        text = (elem.text or "").strip()
        if not children and not elem.attrib:
            if text == "":
                return H["empty_array"]()
            return text_value(text)
        fields = []
        data = {}
        if elem.attrib:
            afields = [field_name(k) for k in elem.attrib]
            data["Attributes"] = StructArray(
                afields, [[{field_name(k): v
                             for k, v in elem.attrib.items()}]])
            fields.append("Attributes")
        grouped = {}
        order = []
        for child in children:
            name = field_name(child.tag)
            if name not in grouped:
                grouped[name] = []
                order.append(name)
            grouped[name].append(elem_to_value(child))
            tail = (child.tail or "").strip()
            if tail:
                text = (text + " " + tail).strip()
        for name in order:
            vals = grouped[name]
            fields.append(name)
            if len(vals) == 1:
                data[name] = vals[0]
            elif all(isinstance(v, StructArray) and v.size == 1
                     and v.fields == vals[0].fields for v in vals):
                data[name] = StructArray(
                    vals[0].fields,
                    [[v.data[0][0]] for v in vals])
            else:
                data[name] = CellArray([[v] for v in vals])
        if text:
            fields.append("Text")
            data["Text"] = text_value(text)
        return StructArray(fields, [[data]])

    def xml2struct(it, a):
        if len(a) != 1 or text_of(a[0]) is None:
            raise EvalError(
                "xml2struct یک ورودی رشته‌ای می‌خواهد: "
                "s = xml2struct('<root><a>1</a></root>') "
                "یا نام فایل XML")
        src = text_of(a[0])
        if "<" not in src:
            if not os.path.isfile(src):
                raise EvalError(
                    f"xml2struct: فایل '{src}' یافت نشد و متن XML "
                    "هم نیست (نشانهٔ < ندارد)")
            with open(src, encoding="utf-8") as fh:
                src = fh.read()
        try:
            root = ET.fromstring(src)
        except ET.ParseError as exc:
            raise EvalError(
                f"xml2struct: XML نامعتبر است: {exc}") from None
        value = elem_to_value(root)
        if not isinstance(value, StructArray):
            value = StructArray(["Text"], [[{"Text": value}]])
        # Wrap under the root tag so the round trip keeps its name.
        name = field_name(root.tag)
        return StructArray([name], [[{name: value}]])

    def scalar_text(v, what):
        if isinstance(v, str):
            return v
        arr = H["as_array"](v)
        if isinstance(arr, str) or arr.ndim > 2:
            raise EvalError(f"struct2xml: {what} به XML بدل نمی‌شود")
        if arr.dtype == bool:
            vals = ["true" if x else "false" for x in arr.ravel()]
        elif np.iscomplexobj(arr):
            raise EvalError("struct2xml: عدد مختلط XML نمی‌شود")
        else:
            vals = [repr(float(x)) if float(x) != int(float(x))
                    else str(int(float(x))) for x in arr.ravel()]
        return " ".join(vals)

    def value_to_elem(tag, v):
        if not _TAG_RE.match(tag):
            raise EvalError(f"struct2xml: نام عنصر '{tag}' نامعتبر است")
        elem = ET.Element(tag)
        if isinstance(v, StructArray):
            if v.size != 1:
                raise EvalError(
                    "struct2xml: آرایهٔ ساختار باید زیر یک فیلد "
                    "باشد تا هر عنصرش یک برچسب شود")
            d = v.data[0][0]
            for f in v.fields:
                fv = d[f]
                if f == "Attributes":
                    if not isinstance(fv, StructArray) or fv.size != 1:
                        raise EvalError(
                            "struct2xml: Attributes ساختار تکی است")
                    for ak in fv.fields:
                        av = fv.data[0][0][ak]
                        if text_of(av) is None:
                            raise EvalError(
                                "struct2xml: مقدار صفت رشته است")
                        elem.set(ak, text_of(av))
                elif f == "Text":
                    elem.text = scalar_text(fv, "Text")
                else:
                    for child in field_elems(f, fv):
                        elem.append(child)
            return elem
        elem.text = scalar_text(v, f"فیلد '{tag}'")
        return elem

    def field_elems(tag, v):
        if isinstance(v, StructArray) and v.size != 1:
            return [value_to_elem(tag, StructArray(
                v.fields, [[d]])) for d in v.flat_column_major()]
        if isinstance(v, CellArray):
            return [value_to_elem(tag, x)
                    for x in v.flat_column_major()]
        return [value_to_elem(tag, v)]

    def struct2xml(it, a):
        if not 1 <= len(a) <= 3 or not isinstance(a[0], StructArray):
            raise EvalError(
                "struct2xml ساختار می‌خواهد: "
                "x = struct2xml(s) یا struct2xml(s, 'root') "
                "یا struct2xml(s, 'root', 'out.xml')")
        s = a[0]
        root_name = "root"
        path = None
        if len(a) >= 2:
            if text_of(a[1]) is None:
                raise EvalError("struct2xml: نام ریشه رشته است")
            root_name = text_of(a[1])
        if len(a) == 3:
            if text_of(a[2]) is None:
                raise EvalError("struct2xml: نام فایل رشته است")
            path = text_of(a[2])
        # A single-field struct whose field matches the default root
        # unwrap: xml2struct output round-trips without a wrapper.
        if len(a) == 1 and s.size == 1 and len(s.fields) == 1:
            root_name = s.fields[0]
            elem = value_to_elem(root_name, s.data[0][0][root_name])
        else:
            elem = value_to_elem(root_name, s)
        ET.indent(elem, space="  ")
        body = ET.tostring(elem, encoding="unicode")
        xml = '<?xml version="1.0" encoding="UTF-8"?>\n' + body + "\n"
        if path is not None:
            try:
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(xml)
            except OSError as exc:
                raise EvalError(
                    f"struct2xml: نوشتن '{path}' نشد: {exc}") from None
        return xml

    return {
        "xml2struct": (xml2struct,
                       "s = xml2struct(xml)  یا  s = xml2struct('data.xml')\n"
                       "درخت XML را به ساختار تودرتو بدل می‌کند: هر برچسب فرزند یک فیلد است، صفت‌ها در فیلد Attributes، متن آمیخته در Text و متن عددی double می‌شود؛ برچسب‌های تکراری آرایهٔ ساختار یا سلول می‌شوند. نتیجه زیر نام برچسب ریشه پیچیده می‌شود تا برگشت‌پذیر بماند.\n"
                       "مثال: s = xml2struct('<root><a>1</a><b>x</b></root>')",
                       (1, 1), "فایل و زمان"),
        "struct2xml": (struct2xml,
                       "x = struct2xml(s)  یا  struct2xml(s, 'root')  یا  struct2xml(s, 'root', 'out.xml')\n"
                       "ساختار تودرتو را به متن XML بدل می‌کند (وارون xml2struct): فیلدها عنصر، Attributes صفت و Text متن عنصر می‌شود؛ با نام فایل، XML در فایل هم نوشته می‌شود و متن برگردانده می‌شود.\n"
                       "مثال: x = struct2xml(struct('a', 1, 'b', 'x'), 'root')",
                       (-1, 1), "فایل و زمان"),
    }
