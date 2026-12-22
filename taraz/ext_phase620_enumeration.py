"""Phase 620: enumeration reflection and lookup.

The core builds enumeration classes and lists members with
enumeration(); this phase adds the missing queries: member names,
numeric values, ordinals, isenum/enumMember, and construction by
name, ordinal or value (enumFromName/enumFromOrdinal/enumFromValue),
plus a one-struct summary (enumInfo).
"""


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

    def resolve_enum_class(it, v, fname):
        if type(v).__name__ == "ClassObject":
            cls = v.cls
        else:
            name = text_of(v)
            cls = None
            if name is not None:
                if name in it.classes:
                    cls = it.classes[name]
                else:
                    for cand in it.classes.values():
                        if name in (cand.name, cand.qualified_name):
                            cls = cand
                            break
            if cls is None:
                raise EvalError(
                    f"{fname}: نام کلاس enumeration یا عضو آن می‌خواهد")
        if not cls.enums:
            raise EvalError(
                f"{fname}: کلاس {cls.name} بلوک enumeration ندارد")
        return cls

    def member_copy(cls, member):
        """A fresh wrapper for a member singleton, mirroring the
        core enumeration(): value classes copy the element dict,
        handle classes share it."""
        elem = member.data[0][0]
        if cls.handle:
            fresh = elem
        else:
            fresh = {k: (val.copy()
                         if type(val).__name__ == "ndarray" else val)
                     for k, val in elem.items()}
        placeholder = [{k: H["empty_array"]() for k in elem}]
        out = type(member)(cls, [placeholder])
        out.data = [[fresh]]
        out.enum_member = member.enum_member
        return out

    def numeric_values(cls, fname):
        """Column of member values when every member carries exactly
        one stored numeric scalar property; else None."""
        stored = [p.name for p in cls.stored_props()]
        if len(stored) != 1:
            return None
        prop = stored[0]
        vals = []
        for member in cls.enums.values():
            v = member.data[0][0].get(prop)
            if type(v).__name__ != "ndarray" or v.size != 1 \
                    or v.dtype == bool or np.iscomplexobj(v):
                return None
            vals.append(float(v.ravel()[0]))
        return vals

    def values_equal(x, y):
        if type(x).__name__ == "ndarray" \
                and type(y).__name__ == "ndarray":
            return x.shape == y.shape and bool(np.all(x == y))
        if isinstance(x, str) or isinstance(y, str):
            return isinstance(x, str) and x == y
        return x is y

    def enum_names(it, a):
        if len(a) != 1:
            raise EvalError("enumNames یک ورودی می‌خواهد: enumNames('Color')")
        cls = resolve_enum_class(it, a[0], "enumNames")
        return cellstr(cls.enums.keys())

    def enum_values(it, a):
        if len(a) != 1:
            raise EvalError(
                "enumValues یک ورودی می‌خواهد: enumValues('Color')")
        cls = resolve_enum_class(it, a[0], "enumValues")
        vals = numeric_values(cls, "enumValues")
        if vals is None:
            raise EvalError(
                f"enumValues: عضوهای {cls.name} مقدار عددی یگانه "
                "ندارند؛ مقدار عددی وقتی هست که کلاس دقیقاً یک ویژگی "
                "ذخیره‌ای عددی اسکالر داشته باشد")
        return np.array([[v] for v in vals], dtype=float)

    def is_enum(it, a):
        if len(a) != 1:
            raise EvalError("isenum یک ورودی می‌خواهد: isenum(x)")
        v = a[0]
        hit = type(v).__name__ == "ClassObject" \
            and v.enum_member is not None
        return H["logical_scalar"](hit)

    def enum_member(it, a):
        if len(a) != 1:
            raise EvalError("enumMember یک ورودی می‌خواهد: enumMember(x)")
        v = a[0]
        if type(v).__name__ != "ClassObject" or v.enum_member is None:
            raise EvalError(
                "enumMember: ورودی عضو enumeration نیست")
        return v.enum_member

    def enum_ordinal(it, a):
        if len(a) != 1:
            raise EvalError("enumOrdinal یک ورودی می‌خواهد: enumOrdinal(x)")
        v = a[0]
        if type(v).__name__ != "ClassObject" or not v.cls.enums:
            raise EvalError(
                "enumOrdinal: ورودی عضو enumeration نیست")
        order = list(v.cls.enums)
        # object arrays of members: enum_member is per-wrapper in the
        # core, so an array built by enumeration() carries it on the
        # wrapper; element identity is matched by stored values
        if v.size == 1 and v.enum_member is not None:
            return num(order.index(v.enum_member) + 1)
        out = []
        for row in v.data:
            out_row = []
            for elem in row:
                hit = None
                for i, name in enumerate(order):
                    ref = v.cls.enums[name].data[0][0]
                    if elem is ref or (
                            set(elem) == set(ref) and all(
                                values_equal(elem[k], ref[k])
                                for k in ref)):
                        hit = i + 1
                        break
                if hit is None:
                    raise EvalError(
                        "enumOrdinal: عنصری از آرایه عضو شناخته‌شدهٔ "
                        f"{v.cls.name} نیست")
                out_row.append(float(hit))
            out.append(out_row)
        return np.array(out, dtype=float)

    def enum_from_name(it, a):
        if len(a) != 2:
            raise EvalError(
                "enumFromName دو ورودی می‌خواهد: "
                "enumFromName('Color', 'Red')")
        cls = resolve_enum_class(it, a[0], "enumFromName")
        name = text_of(a[1])
        if name is None or name not in cls.enums:
            raise EvalError(
                f"enumFromName: کلاس {cls.name} عضو {name!r} ندارد؛ "
                "عضوها: " + ", ".join(cls.enums))
        return member_copy(cls, cls.enums[name])

    def enum_from_ordinal(it, a):
        if len(a) != 2:
            raise EvalError(
                "enumFromOrdinal دو ورودی می‌خواهد: "
                "enumFromOrdinal('Color', 2)")
        cls = resolve_enum_class(it, a[0], "enumFromOrdinal")
        k = H["scalar"](a[1])
        if k != int(k) or not 1 <= k <= len(cls.enums):
            raise EvalError(
                f"enumFromOrdinal: رتبه میان 1 و {len(cls.enums)} است")
        member = list(cls.enums.values())[int(k) - 1]
        return member_copy(cls, member)

    def enum_from_value(it, a):
        if len(a) != 2:
            raise EvalError(
                "enumFromValue دو ورودی می‌خواهد: "
                "enumFromValue('Color', 2)")
        cls = resolve_enum_class(it, a[0], "enumFromValue")
        vals = numeric_values(cls, "enumFromValue")
        if vals is None:
            raise EvalError(
                f"enumFromValue: عضوهای {cls.name} مقدار عددی یگانه "
                "ندارند")
        want = H["scalar"](a[1])
        hits = [i for i, v in enumerate(vals) if v == want]
        if not hits:
            raise EvalError(
                f"enumFromValue: عضوی با مقدار {want:g} نیست؛ "
                f"مقدارها: {vals}")
        if len(hits) > 1:
            names = [list(cls.enums)[i] for i in hits]
            raise EvalError(
                f"enumFromValue: مقدار {want:g} میان عضوها یکتا "
                f"نیست ({', '.join(names)})؛ enumFromName به کار ببر")
        member = list(cls.enums.values())[hits[0]]
        return member_copy(cls, member)

    def enum_info(it, a):
        if len(a) != 1:
            raise EvalError("enumInfo یک ورودی می‌خواهد: enumInfo('Color')")
        cls = resolve_enum_class(it, a[0], "enumInfo")
        vals = numeric_values(cls, "enumInfo")
        fields = ["Name", "QualifiedName", "Members", "Count",
                  "Values", "HasNumericValues", "PropertyNames",
                  "IsHandle"]
        row = {
            "Name": cls.name,
            "QualifiedName": cls.qualified_name,
            "Members": cellstr(cls.enums.keys()),
            "Count": num(len(cls.enums)),
            "Values": (np.array([[v] for v in vals], dtype=float)
                       if vals is not None else H["empty_array"]()),
            "HasNumericValues": H["logical_scalar"](vals is not None),
            "PropertyNames": cellstr(p.name for p in cls.props.values()),
            "IsHandle": H["logical_scalar"](cls.handle),
        }
        return StructArray(fields, [[row]])

    demo = ("classdef Color; enumeration; Red(1); Green(2); Blue(4); "
            "end; properties; v; end; methods; "
            "function obj = Color(v); obj.v = v; end; end; end; ")
    return {
        "enumNames": (
            enum_names,
            "c = enumNames('Color')  یا  c = enumNames(Color.Red)\n"
            "نام عضوهای enumeration به ترتیب اعلان در سلول ستونی.\n"
            f"مثال: {demo}c = enumNames('Color')",
            (1, 1), "کلاس و شیء"),
        "enumValues": (
            enum_values,
            "v = enumValues('Color')\n"
            "مقدار عددی عضوها در ستون، وقتی کلاس دقیقاً یک ویژگی "
            "ذخیره‌ای عددی اسکالر دارد؛ وگرنه خطاست.\n"
            f"مثال: {demo}v = enumValues('Color')",
            (1, 1), "کلاس و شیء"),
        "isenum": (
            is_enum,
            "tf = isenum(x)\n"
            "آیا x عضو یک کلاس enumeration است؛ برای هر مقدار دیگر "
            "نادرست است.\n"
            f"مثال: {demo}tf = isenum(Color.Red)",
            (1, 1), "کلاس و شیء"),
        "enumMember": (
            enum_member,
            "s = enumMember(x)\n"
            "نام عضو enumeration به‌صورت متن؛ ورودی غیرعضو خطاست.\n"
            f"مثال: {demo}s = enumMember(Color.Green)",
            (1, 1), "کلاس و شیء"),
        "enumOrdinal": (
            enum_ordinal,
            "k = enumOrdinal(x)\n"
            "رتبهٔ عضو در ترتیب اعلان، از 1؛ برای آرایهٔ عضوها ماتریس "
            "هم‌اندازه برمی‌گردد.\n"
            f"مثال: {demo}k = enumOrdinal(Color.Blue)",
            (1, 1), "کلاس و شیء"),
        "enumFromName": (
            enum_from_name,
            "m = enumFromName('Color', 'Green')\n"
            "عضو enumeration از روی نامش؛ نام ناشناخته خطاست و فهرست "
            "عضوها را می‌گوید.\n"
            f"مثال: {demo}m = enumFromName('Color', 'Green')",
            (2, 1), "کلاس و شیء"),
        "enumFromOrdinal": (
            enum_from_ordinal,
            "m = enumFromOrdinal('Color', 2)\n"
            "عضو enumeration از روی رتبه‌اش در ترتیب اعلان (از 1).\n"
            f"مثال: {demo}m = enumFromOrdinal('Color', 2)",
            (2, 1), "کلاس و شیء"),
        "enumFromValue": (
            enum_from_value,
            "m = enumFromValue('Color', 4)\n"
            "عضو enumeration از روی مقدار عددی یگانه‌اش؛ مقدار تکراری "
            "میان عضوها خطاست.\n"
            f"مثال: {demo}m = enumFromValue('Color', 4)",
            (2, 1), "کلاس و شیء"),
        "enumInfo": (
            enum_info,
            "info = enumInfo('Color')\n"
            "خلاصهٔ کلاس enumeration: نام و نام کامل، عضوها و شمارشان، "
            "مقدارهای عددی (اگر یگانه باشند)، نام ویژگی‌ها و handle بودن.\n"
            f"مثال: {demo}info = enumInfo('Color')",
            (1, 1), "کلاس و شیء"),
    }
