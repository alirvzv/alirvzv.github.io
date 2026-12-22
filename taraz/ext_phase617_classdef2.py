"""Phase 617: advanced classdef introspection.

superclasses (the MATLAB function the core lacked), a one-struct
class summary (classInfo), and full declaration tables for methods
and properties (methodInfo / propertyInfo): access, static/abstract/
sealed/hidden flags, defining class (origin), signatures, declared
type/size and validators.  Every entry point accepts an object or a
class name.  Reflection sees private members too, as meta.* does in
MATLAB; reading a private property value is still the core's business.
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

    def resolve(it, v, fname):
        """ClassDef from an object or a class name; None for a plain
        builtin-typed value, EvalError for an unknown class name."""
        if type(v).__name__ == "ClassObject":
            return v.cls
        name = text_of(v)
        if name is not None:
            if name in it.classes:
                return it.classes[name]
            for cls in it.classes.values():
                if name in (cls.name, cls.qualified_name):
                    return cls
            if name in ("double", "logical", "char", "string", "cell",
                        "struct", "function_handle", "table",
                        "datetime", "duration", "categorical"):
                return None
            raise EvalError(
                f"{fname}: کلاس '{name}' تعریف نشده است؛ نخست "
                "classdef آن را اجرا کن")
        return None

    def need_class(it, v, fname):
        cls = resolve(it, v, fname)
        if cls is None:
            raise EvalError(
                f"{fname}: شیء کلاس classdef یا نام کلاس می‌خواهد")
        return cls

    def ancestors(cls):
        out = []
        cur = cls.super_def
        while cur is not None:
            out.append(cur.qualified_name)
            cur = cur.super_def
        # builtin roots the core models as flags, not ClassDefs
        if cls.handle and "handle" not in out \
                and not any(n.endswith("TestCase") for n in out):
            out.append("handle")
        if cls.copyable and "matlab.mixin.Copyable" not in out:
            out.append("matlab.mixin.Copyable")
        return out

    def superclasses(it, a):
        if len(a) != 1:
            raise EvalError(
                "superclasses یک ورودی می‌خواهد: superclasses(obj)")
        cls = resolve(it, a[0], "superclasses")
        if cls is None:
            return CellArray([])  # builtin type: no superclasses
        return cellstr(ancestors(cls))

    def class_info(it, a):
        if len(a) != 1:
            raise EvalError("classInfo یک ورودی می‌خواهد: classInfo(obj)")
        cls = need_class(it, a[0], "classInfo")
        fields = ["Name", "QualifiedName", "Package", "Superclass",
                  "Superclasses", "IsHandle", "IsAbstract", "IsSealed",
                  "IsCopyable", "IsEnumeration", "PropertyCount",
                  "MethodCount", "EventCount", "EnumCount",
                  "MissingAbstract", "PropertyNames", "MethodNames",
                  "EventNames", "EnumMembers"]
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
            "PropertyCount": num(len(cls.props)),
            "MethodCount": num(len(cls.methods)),
            "EventCount": num(len(cls.events)),
            "EnumCount": num(len(cls.enums)),
            "MissingAbstract": cellstr(cls.missing_abstract()),
            "PropertyNames": cellstr(cls.props.keys()),
            "MethodNames": cellstr(cls.methods.keys()),
            "EventNames": cellstr(cls.events.keys()),
            "EnumMembers": cellstr(cls.enums.keys()),
        }
        return StructArray(fields, [[row]])

    def method_row(cls, m):
        return {
            "Name": m.name,
            "Access": m.access,
            "Static": logi(m.static),
            "Abstract": logi(m.abstract),
            "Sealed": logi(m.sealed),
            "Hidden": logi(m.hidden),
            "Origin": m.origin.qualified_name,
            "IsConstructor": logi(m.name == m.origin.name),
            "IsAccessor": logi(m.name.startswith(("get.", "set."))),
            "NumInputs": num(len(m.params)),
            "NumOutputs": num(len(m.outputs)),
            "Inputs": cellstr(m.params),
            "Outputs": cellstr(m.outputs),
            "TestKind": m.test_kind or "",
            "Inherited": logi(m.origin is not cls),
        }

    METHOD_FIELDS = ["Name", "Access", "Static", "Abstract", "Sealed",
                     "Hidden", "Origin", "IsConstructor", "IsAccessor",
                     "NumInputs", "NumOutputs", "Inputs", "Outputs",
                     "TestKind", "Inherited"]

    def method_info(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "methodInfo یک یا دو ورودی می‌خواهد: "
                "methodInfo(obj[, 'name'])")
        cls = need_class(it, a[0], "methodInfo")
        if len(a) == 2:
            name = text_of(a[1])
            if name is None or name not in cls.methods:
                raise EvalError(
                    f"methodInfo: کلاس {cls.name} متد {name!r} ندارد؛ "
                    "متدها: " + ", ".join(cls.methods))
            rows = [method_row(cls, cls.methods[name])]
        else:
            rows = [method_row(cls, m) for m in cls.methods.values()]
        return StructArray(METHOD_FIELDS, [[r] for r in rows])

    def property_row(cls, p):
        size = p.size_spec
        return {
            "Name": p.name,
            "Access": p.get_access,
            "SetAccess": p.set_access,
            "Constant": logi(p.constant),
            "Dependent": logi(p.dependent),
            "Hidden": logi(p.hidden),
            "Abstract": logi(p.abstract),
            "Type": p.type_name or "",
            "Size": (np.array([[float(d) if d is not None
                                 else np.nan for d in size]])
                     if size else H["empty_array"]()),
            "Origin": p.origin.qualified_name,
            "HasDefault": logi(p.default is not None),
            "Validators": cellstr(v[0] for v in p.validators),
            "Inherited": logi(p.origin is not cls),
        }

    PROP_FIELDS = ["Name", "Access", "SetAccess", "Constant",
                   "Dependent", "Hidden", "Abstract", "Type", "Size",
                   "Origin", "HasDefault", "Validators", "Inherited"]

    def property_info(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "propertyInfo یک یا دو ورودی می‌خواهد: "
                "propertyInfo(obj[, 'name'])")
        cls = need_class(it, a[0], "propertyInfo")
        if len(a) == 2:
            name = text_of(a[1])
            if name is None or name not in cls.props:
                raise EvalError(
                    f"propertyInfo: کلاس {cls.name} ویژگی {name!r} "
                    "ندارد؛ ویژگی‌ها: " + ", ".join(cls.props))
            rows = [property_row(cls, cls.props[name])]
        else:
            rows = [property_row(cls, p) for p in cls.props.values()]
        return StructArray(PROP_FIELDS, [[r] for r in rows])

    demo = ("classdef Animal < handle; properties; Name = 'x'; end; "
            "methods; function y = speak(obj); y = obj.Name; end; "
            "end; end; classdef Dog < Animal; end; d = Dog(); ")
    return {
        "superclasses": (
            superclasses,
            "c = superclasses(obj)  یا  c = superclasses('Dog')\n"
            "نام ابرکلاس‌ها به ترتیب از نزدیک‌ترین تا ریشه در سلول ستونی؛ "
            "برای کلاس handle ریشهٔ 'handle' هم در پایان است و برای نوع "
            "پایه (double و مانند آن) سلول تهی برمی‌گردد.\n"
            f"مثال: {demo}c = superclasses(d)",
            (1, 1), "کلاس و شیء"),
        "classInfo": (
            class_info,
            "info = classInfo(obj)  یا  info = classInfo('Dog')\n"
            "خلاصهٔ کلاس در یک ساختار: نام و نام کامل و بسته و ابرکلاس‌ها، "
            "پرچم‌های handle/abstract/sealed/copyable/enumeration، شمار و "
            "نام ویژگی‌ها و متدها و رویدادها و عضوهای enumeration و "
            "عضوهای abstract پیاده‌نشده (MissingAbstract).\n"
            f"مثال: {demo}info = classInfo(d)",
            (1, 1), "کلاس و شیء"),
        "methodInfo": (
            method_info,
            "t = methodInfo(obj)  یا  t = methodInfo(obj, 'speak')\n"
            "جدول اعلان متدها (ساختار ستونی): دسترسی، Static/Abstract/"
            "Sealed/Hidden، کلاس تعریف‌کننده (Origin)، سازنده یا "
            "get/set بودن، شمار و نام ورودی و خروجی، نوع تست واحد و "
            "ارثی بودن. متدهای private هم در بازتاب دیده می‌شوند.\n"
            f"مثال: {demo}t = methodInfo(d, 'speak')",
            (-1, 1), "کلاس و شیء"),
        "propertyInfo": (
            property_info,
            "t = propertyInfo(obj)  یا  t = propertyInfo(obj, 'Name')\n"
            "جدول اعلان ویژگی‌ها (ساختار ستونی): دسترسی خواندن و نوشتن، "
            "Constant/Dependent/Hidden/Abstract، نوع و اندازهٔ اعلان‌شده "
            "(در Size مقدار NaN یعنی هر اندازه)، کلاس تعریف‌کننده، "
            "داشتن مقدار پیش‌فرض، اعتبارسنج‌ها و ارثی بودن.\n"
            f"مثال: {demo}t = propertyInfo(d)",
            (-1, 1), "کلاس و شیء"),
    }
