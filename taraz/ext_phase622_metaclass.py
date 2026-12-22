"""Phase 622: metaclass reflection.

Taraz has no ?Class syntax and no meta.class objects; this phase
provides the same information as plain structs: metaClass (identity,
flags, member name lists), metaProperty / metaMethod / metaEvent
(one member's full declaration, error if absent), and classGraph
(the inheritance graph of every class defined in the session).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def logi(b):
        return H["logical_scalar"](bool(b))

    def cellstr(names):
        names = list(names)
        return CellArray([[n] for n in names]) if names \
            else CellArray([])

    def need_class(it, v, fname):
        if type(v).__name__ == "ClassObject":
            return v.cls
        name = text_of(v)
        if name is not None:
            if name in it.classes:
                return it.classes[name]
            for cls in it.classes.values():
                if name in (cls.name, cls.qualified_name):
                    return cls
            raise EvalError(
                f"{fname}: کلاس '{name}' تعریف نشده است؛ نخست "
                "classdef آن را اجرا کن")
        raise EvalError(f"{fname}: شیء یا نام کلاس می‌خواهد")

    def ancestors(cls):
        out = []
        cur = cls.super_def
        while cur is not None:
            out.append(cur.qualified_name)
            cur = cur.super_def
        if cls.handle and "handle" not in out \
                and not any(n.endswith("TestCase") for n in out):
            out.append("handle")
        if cls.copyable and "matlab.mixin.Copyable" not in out:
            out.append("matlab.mixin.Copyable")
        return out

    def meta_class(it, a):
        if len(a) != 1:
            raise EvalError("metaClass یک ورودی می‌خواهد: metaClass(obj)")
        cls = need_class(it, a[0], "metaClass")
        fields = ["Name", "QualifiedName", "Package", "Superclass",
                  "Superclasses", "IsHandle", "IsAbstract", "IsSealed",
                  "IsCopyable", "IsEnumeration", "Properties",
                  "Methods", "Events", "EnumMembers",
                  "MissingAbstract"]
        row = {
            "Name": cls.name,
            "QualifiedName": cls.qualified_name,
            "Package": cls.package or "",
            "Superclass": cls.super_name or "",
            "Superclasses": cellstr(ancestors(cls)),
            "IsHandle": logi(cls.handle),
            "IsAbstract": logi(cls.is_abstract),
            "IsSealed": logi(cls.sealed),
            "IsCopyable": logi(cls.copyable),
            "IsEnumeration": logi(bool(cls.enums)),
            "Properties": cellstr(cls.props.keys()),
            "Methods": cellstr(cls.methods.keys()),
            "Events": cellstr(cls.events.keys()),
            "EnumMembers": cellstr(cls.enums.keys()),
            "MissingAbstract": cellstr(cls.missing_abstract()),
        }
        return StructArray(fields, [[row]])

    def member_name(fname, a):
        if len(a) != 2 or text_of(a[1]) is None:
            raise EvalError(
                f"{fname} دو ورودی می‌خواهد: {fname}(obj, 'name')")
        return text_of(a[1])

    def meta_property(it, a):
        name = member_name("metaProperty", a)
        cls = need_class(it, a[0], "metaProperty")
        if name not in cls.props:
            raise EvalError(
                f"metaProperty: کلاس {cls.name} ویژگی '{name}' ندارد؛ "
                "ویژگی‌ها: " + ", ".join(cls.props))
        p = cls.props[name]
        fields = ["Name", "DefiningClass", "GetAccess", "SetAccess",
                  "Constant", "Dependent", "Hidden", "Abstract",
                  "Type", "Size", "HasDefault", "Validators",
                  "Inherited"]
        row = {
            "Name": p.name,
            "DefiningClass": p.origin.qualified_name,
            "GetAccess": p.get_access,
            "SetAccess": p.set_access,
            "Constant": logi(p.constant),
            "Dependent": logi(p.dependent),
            "Hidden": logi(p.hidden),
            "Abstract": logi(p.abstract),
            "Type": p.type_name or "",
            "Size": (np.array([[float(d) if d is not None else np.nan
                                 for d in p.size_spec]])
                     if p.size_spec else H["empty_array"]()),
            "HasDefault": logi(p.default is not None),
            "Validators": cellstr(v[0] for v in p.validators),
            "Inherited": logi(p.origin is not cls),
        }
        return StructArray(fields, [[row]])

    def meta_method(it, a):
        name = member_name("metaMethod", a)
        cls = need_class(it, a[0], "metaMethod")
        if name not in cls.methods:
            raise EvalError(
                f"metaMethod: کلاس {cls.name} متد '{name}' ندارد؛ "
                "متدها: " + ", ".join(cls.methods))
        m = cls.methods[name]
        fields = ["Name", "DefiningClass", "Access", "Static",
                  "Abstract", "Sealed", "Hidden", "IsConstructor",
                  "IsAccessor", "Inputs", "Outputs", "NumInputs",
                  "NumOutputs", "HasArgumentsBlock", "TestKind",
                  "Inherited"]
        row = {
            "Name": m.name,
            "DefiningClass": m.origin.qualified_name,
            "Access": m.access,
            "Static": logi(m.static),
            "Abstract": logi(m.abstract),
            "Sealed": logi(m.sealed),
            "Hidden": logi(m.hidden),
            "IsConstructor": logi(m.name == m.origin.name),
            "IsAccessor": logi(m.name.startswith(("get.", "set."))),
            "Inputs": cellstr(m.params),
            "Outputs": cellstr(m.outputs),
            "NumInputs": num(len(m.params)),
            "NumOutputs": num(len(m.outputs)),
            "HasArgumentsBlock": logi(m.argspec is not None),
            "TestKind": m.test_kind or "",
            "Inherited": logi(m.origin is not cls),
        }
        return StructArray(fields, [[row]])

    def meta_event(it, a):
        name = member_name("metaEvent", a)
        cls = need_class(it, a[0], "metaEvent")
        if name not in cls.events:
            raise EvalError(
                f"metaEvent: کلاس {cls.name} رویداد '{name}' ندارد؛ "
                "رویدادها: " + (", ".join(cls.events) or "هیچ"))
        notify_access, listen_access, origin = cls.events[name]
        fields = ["Name", "DefiningClass", "NotifyAccess",
                  "ListenAccess", "Inherited"]
        row = {
            "Name": name,
            "DefiningClass": origin.qualified_name,
            "NotifyAccess": notify_access,
            "ListenAccess": listen_access,
            "Inherited": logi(origin is not cls),
        }
        return StructArray(fields, [[row]])

    def class_graph(it, a):
        if a:
            raise EvalError("classGraph ورودی نمی‌گیرد: g = classGraph()")
        classes = list(it.classes.values())
        node_fields = ["Name", "QualifiedName", "Package", "IsHandle",
                       "IsAbstract", "IsSealed"]
        node_rows = [{
            "Name": cls.name,
            "QualifiedName": cls.qualified_name,
            "Package": cls.package or "",
            "IsHandle": logi(cls.handle),
            "IsAbstract": logi(cls.is_abstract),
            "IsSealed": logi(cls.sealed),
        } for cls in classes]
        edge_fields = ["Child", "Parent"]
        edge_rows = []
        for cls in classes:
            if cls.super_def is not None:
                edge_rows.append({
                    "Child": cls.qualified_name,
                    "Parent": cls.super_def.qualified_name})
            elif cls.handle:
                edge_rows.append({"Child": cls.qualified_name,
                                  "Parent": "handle"})
            if cls.copyable and cls.super_name != "matlab.mixin.Copyable":
                edge_rows.append({"Child": cls.qualified_name,
                                  "Parent": "matlab.mixin.Copyable"})
        fields = ["Nodes", "Edges", "NodeCount", "EdgeCount"]
        row = {
            "Nodes": StructArray(node_fields, [[r] for r in node_rows]),
            "Edges": StructArray(edge_fields, [[r] for r in edge_rows]),
            "NodeCount": num(len(node_rows)),
            "EdgeCount": num(len(edge_rows)),
        }
        return StructArray(fields, [[row]])

    demo = ("classdef Animal < handle; properties; Name = 'x'; end; "
            "events; Fed; end; methods; "
            "function y = speak(obj); y = obj.Name; end; end; end; "
            "classdef Dog < Animal; end; d = Dog(); ")
    return {
        "metaClass": (
            meta_class,
            "mc = metaClass(obj)  یا  mc = metaClass('Dog')\n"
            "فراکلاس به‌صورت ساختار: نام و نام کامل و بسته و ابرکلاس‌ها، "
            "پرچم‌های handle/abstract/sealed/copyable/enumeration و "
            "فهرست نام ویژگی‌ها و متدها و رویدادها و عضوهای enumeration "
            "و عضوهای abstract پیاده‌نشده. معادل ?Class و meta.class در "
            "متلب، بی نحو تازه.\n"
            f"مثال: {demo}mc = metaClass(d)",
            (1, 1), "کلاس و شیء"),
        "metaProperty": (
            meta_property,
            "mp = metaProperty(obj, 'Name')\n"
            "اعلان کامل یک ویژگی: کلاس تعریف‌کننده، دسترسی خواندن و "
            "نوشتن، Constant/Dependent/Hidden/Abstract، نوع و اندازهٔ "
            "اعلان‌شده، پیش‌فرض و اعتبارسنج‌ها و ارثی بودن.\n"
            f"مثال: {demo}mp = metaProperty(d, 'Name')",
            (2, 1), "کلاس و شیء"),
        "metaMethod": (
            meta_method,
            "mm = metaMethod(obj, 'speak')\n"
            "اعلان کامل یک متد: کلاس تعریف‌کننده، دسترسی، "
            "Static/Abstract/Sealed/Hidden، سازنده یا get/set بودن، "
            "نام و شمار ورودی و خروجی، داشتن بلوک arguments، نوع تست "
            "واحد و ارثی بودن.\n"
            f"مثال: {demo}mm = metaMethod(d, 'speak')",
            (2, 1), "کلاس و شیء"),
        "metaEvent": (
            meta_event,
            "me = metaEvent(obj, 'Fed')\n"
            "اعلان یک رویداد: کلاس تعریف‌کننده و دسترسی اعلان "
            "(NotifyAccess) و شنیدن (ListenAccess) و ارثی بودن.\n"
            f"مثال: {demo}me = metaEvent(d, 'Fed')",
            (2, 1), "کلاس و شیء"),
        "classGraph": (
            class_graph,
            "g = classGraph()\n"
            "گراف وراثت همهٔ کلاس‌های تعریف‌شده در نشست: g.Nodes "
            "(نام و بسته و پرچم‌ها) و g.Edges (Child و Parent) و "
            "شمارها؛ ریشهٔ handle و matlab.mixin.Copyable هم یال دارند.\n"
            f"مثال: {demo}g = classGraph()",
            (0, 1), "کلاس و شیء"),
    }
