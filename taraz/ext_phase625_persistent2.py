"""Phase 625: persistent and global variables, managed programmatically.

MATLAB only reaches these through declarations inside functions;
this phase adds inspection and control from anywhere: snapshots
(globalVars / persistentVars / persistentInfo), programmatic access
(getGlobal/setGlobal/isGlobal, getPersistent/setPersistent -- the
latter can pre-seed a function's persistent state before its first
call, which is exactly what unit tests want), and targeted clearing
(clearGlobals / clearPersistent).
"""
import re

_IDENT = re.compile(r"^[A-Za-z]\w*$")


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

    def struct_of(mapping):
        return StructArray(list(mapping), [[dict(mapping)]]) \
            if mapping else StructArray([], [[]])

    def ident(fname, v, what="نام متغیر"):
        name = text_of(v)
        if name is None or not _IDENT.match(name.strip()):
            raise EvalError(
                f"{fname}: {what} شناسهٔ معتبر می‌خواهد: '{name}'")
        return name.strip()

    def fn_key(name):
        return ("fn", name)

    def global_vars(it, a):
        if a:
            raise EvalError("globalVars ورودی نمی‌گیرد: s = globalVars()")
        return struct_of(dict(it._globals))

    def persistent_vars(it, a):
        if len(a) > 1:
            raise EvalError(
                "persistentVars حداکثر یک ورودی می‌خواهد: "
                "persistentVars('cnt')")
        if a:
            name = ident("persistentVars", a[0], "نام تابع")
            store = it._persistents.get(fn_key(name))
            if store is None:
                raise EvalError(
                    f"persistentVars: تابع {name} حالت ماندگار "
                    "ثبت‌شده‌ای ندارد (هنوز صدا زده نشده یا پاک شده)")
            return struct_of(dict(store))
        fields = ["Function", "Names", "Count"]
        rows = []
        for key, store in it._persistents.items():
            label = key[1] if key[0] == "fn" else "<nested>"
            rows.append({"Function": label,
                         "Names": cellstr(sorted(store)),
                         "Count": num(len(store))})
        rows.sort(key=lambda r: r["Function"])
        return StructArray(fields, [[r] for r in rows])

    def persistent_info(it, a):
        if a:
            raise EvalError(
                "persistentInfo ورودی نمی‌گیرد: info = persistentInfo()")
        fn_names = sorted(key[1] for key in it._persistents
                          if key[0] == "fn")
        fields = ["GlobalNames", "GlobalCount", "PersistentFunctions",
                  "PersistentVariableCount"]
        row = {
            "GlobalNames": cellstr(sorted(it._globals)),
            "GlobalCount": num(len(it._globals)),
            "PersistentFunctions": cellstr(fn_names),
            "PersistentVariableCount": num(
                sum(len(s) for s in it._persistents.values())),
        }
        return StructArray(fields, [[row]])

    def clear_persistent(it, a):
        if len(a) > 1:
            raise EvalError(
                "clearPersistent حداکثر یک ورودی می‌خواهد: "
                "clearPersistent('cnt')")
        if a:
            name = ident("clearPersistent", a[0], "نام تابع")
            store = it._persistents.pop(fn_key(name), None)
            return num(len(store) if store else 0)
        total = sum(len(s) for s in it._persistents.values())
        it._persistents.clear()
        return num(total)

    def clear_globals(it, a):
        if not a:
            total = len(it._globals)
            it._globals.clear()
            return num(total)
        removed = 0
        for v in a:
            name = ident("clearGlobals", v)
            if it._globals.pop(name, None) is not None:
                removed += 1
        return num(removed)

    def set_global(it, a):
        if len(a) != 2:
            raise EvalError(
                "setGlobal دو ورودی می‌خواهد: setGlobal('g', value)")
        name = ident("setGlobal", a[0])
        it._globals[name] = a[1]
        return H["logical_scalar"](True)

    def get_global(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "getGlobal یک یا دو ورودی می‌خواهد: "
                "v = getGlobal('g'[, default])")
        name = ident("getGlobal", a[0])
        if name in it._globals:
            return it._globals[name]
        if len(a) == 2:
            return a[1]
        raise EvalError(
            f"getGlobal: متغیر سراسری '{name}' مقدار ندارد")

    def is_global(it, a):
        if len(a) != 1:
            raise EvalError("isGlobal یک ورودی می‌خواهد: isGlobal('g')")
        name = ident("isGlobal", a[0])
        return H["logical_scalar"](name in it._globals)

    def set_persistent(it, a):
        if len(a) != 3:
            raise EvalError(
                "setPersistent سه ورودی می‌خواهد: "
                "setPersistent('cnt', 'n', 100)")
        fname = ident("setPersistent", a[0], "نام تابع")
        name = ident("setPersistent", a[1])
        store = it._persistents.setdefault(fn_key(fname), {})
        store[name] = a[2]
        return H["logical_scalar"](True)

    def get_persistent(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "getPersistent دو یا سه ورودی می‌خواهد: "
                "v = getPersistent('cnt', 'n'[, default])")
        fname = ident("getPersistent", a[0], "نام تابع")
        name = ident("getPersistent", a[1])
        store = it._persistents.get(fn_key(fname), {})
        if name in store:
            return store[name]
        if len(a) == 3:
            return a[2]
        raise EvalError(
            f"getPersistent: متغیر ماندگار {fname}.{name} مقدار ندارد")

    demo = ("function y = cnt(); persistent n; "
            "if isempty(n); n = 0; end; n = n+1; y = n; end; ")
    return {
        "globalVars": (
            global_vars,
            "s = globalVars()\n"
            "عکس لحظه‌ای همهٔ متغیرهای سراسری در یک ساختار.\n"
            "مثال: global g; g = 7; s = globalVars()",
            (0, 1), "تابع"),
        "persistentVars": (
            persistent_vars,
            "t = persistentVars()  یا  s = persistentVars('cnt')\n"
            "بی‌ورودی: جدول حالت‌های ماندگار (Function و Names و "
            "Count)؛ با نام تابع: مقدارهای ماندگار همان تابع در "
            "ساختار. تابع صدا‌نزده خطاست.\n"
            f"مثال: {demo}cnt(); cnt(); s = persistentVars('cnt')",
            (-1, 1), "تابع"),
        "persistentInfo": (
            persistent_info,
            "info = persistentInfo()\n"
            "خلاصه: نام و شمار متغیرهای سراسری، نام تابع‌های دارای "
            "حالت ماندگار و شمار کل متغیرهای ماندگار.\n"
            f"مثال: {demo}cnt(); info = persistentInfo()",
            (0, 1), "تابع"),
        "clearPersistent": (
            clear_persistent,
            "n = clearPersistent('cnt')  یا  n = clearPersistent()\n"
            "حالت ماندگار یک تابع (یا همه) را پاک می‌کند و شمار "
            "متغیرهای پاک‌شده را می‌دهد؛ فراخوانی بعدی از صفر آغاز "
            "می‌شود. تابع بی‌حالت صفر می‌دهد.\n"
            f"مثال: {demo}cnt(); n = clearPersistent('cnt'); y = cnt()",
            (-1, 1), "تابع"),
        "clearGlobals": (
            clear_globals,
            "n = clearGlobals('g', ...)  یا  n = clearGlobals()\n"
            "متغیرهای سراسری نام‌برده (یا همه) را پاک می‌کند و شمار "
            "پاک‌شده را می‌دهد.\n"
            "مثال: global g; g = 7; n = clearGlobals('g')",
            (-1, 1), "تابع"),
        "setGlobal": (
            set_global,
            "ok = setGlobal('g', value)\n"
            "متغیر سراسری را برنامه‌ای می‌نشاند؛ تابع‌هایی که global g "
            "اعلان کرده‌اند همان مقدار را می‌بینند.\n"
            "مثال: setGlobal('g', 7); global g; y = g",
            (2, 1), "تابع"),
        "getGlobal": (
            get_global,
            "v = getGlobal('g')  یا  v = getGlobal('g', default)\n"
            "مقدار متغیر سراسری بی اعلان global؛ نبودنش بی پیش‌فرض "
            "خطاست.\n"
            "مثال: global g; g = 7; v = getGlobal('g')",
            (-1, 1), "تابع"),
        "isGlobal": (
            is_global,
            "tf = isGlobal('g')\n"
            "آیا متغیر سراسری در انبار سراسری هست (اعلان‌شدهٔ بی‌مقدار "
            "هم هست شمرده می‌شود).\n"
            "مثال: global g; g = 7; tf = isGlobal('g')",
            (1, 1), "تابع"),
        "setPersistent": (
            set_persistent,
            "ok = setPersistent('cnt', 'n', 100)\n"
            "متغیر ماندگار تابع را برنامه‌ای می‌نشاند؛ پیش از نخستین "
            "فراخوانی هم کار می‌کند و حالت آغازین تست را می‌سازد.\n"
            f"مثال: {demo}setPersistent('cnt', 'n', 41); y = cnt()",
            (3, 1), "تابع"),
        "getPersistent": (
            get_persistent,
            "v = getPersistent('cnt', 'n')  یا  "
            "v = getPersistent('cnt', 'n', default)\n"
            "مقدار متغیر ماندگار تابع؛ نبودنش بی پیش‌فرض خطاست.\n"
            f"مثال: {demo}cnt(); v = getPersistent('cnt', 'n')",
            (-1, 1), "تابع"),
    }
