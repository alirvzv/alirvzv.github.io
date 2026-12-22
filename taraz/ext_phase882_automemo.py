"""Phase 882: automatic memoization with LRU bound (automemo).

memoize wraps a handle and needs the wrapper kept around.
automemo needs no wrapper: automemo(f, x) caches by handle
identity plus argument value in one shared LRU cache, so repeat
calls anywhere hit.  Capacity is bounded (default 1024, settable
per call with 'Capacity'); the least recently used entry is
evicted.  automemoInfo reports hits/misses/evictions and
automemoClear empties the cache.  Results are copied on the way
out so a caller mutating its array cannot poison the cache.
"""
from collections import OrderedDict


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    cache = OrderedDict()
    stats = {"hits": 0, "misses": 0, "evictions": 0,
             "capacity": 1024}

    def num(x):
        return np.array([[float(x)]])

    def auto_memo(it, a):
        if len(a) < 2 or type(a[0]).__name__ != "FunctionHandle":
            raise EvalError(
                "automemo دستگیره و ورودی می‌خواهد: "
                "y = automemo(f, x)")
        opts = H["name_value"]("automemo", list(a[2:]),
                               ["Capacity"]) if len(a) > 2 else {}
        if "Capacity" in opts:
            raw = H["scalar"](opts["Capacity"])
            if raw != int(raw) or not 1 <= raw <= 100000:
                raise EvalError(
                    "automemo: Capacity میان 1 و 100000 است")
            stats["capacity"] = int(raw)
        if H["text_of"](a[1]) is not None:
            raise EvalError("automemo: ورودی آرایهٔ عددی است")
        arr = H["as_array"](a[1])
        if not isinstance(arr, np.ndarray) or arr.size == 0:
            raise EvalError("automemo: ورودی آرایهٔ عددی ناتهی است")
        if arr.size > 1000000:
            raise EvalError("automemo: ورودی بیش از اندازه بزرگ است")
        key = (id(a[0]), arr.shape, str(arr.dtype),
               np.asarray(arr).tobytes())
        entry = cache.get(key)
        if entry is not None and entry[0] is a[0]:
            cache.move_to_end(key)
            stats["hits"] += 1
            return np.array(entry[1], copy=True)
        stats["misses"] += 1
        result = H["as_array"](it.call_handle(a[0], [arr], 1))
        if not isinstance(result, np.ndarray):
            raise EvalError("automemo: f آرایهٔ عددی برمی‌گرداند")
        cache[key] = (a[0], np.array(result, copy=True))
        cache.move_to_end(key)
        while len(cache) > stats["capacity"]:
            cache.popitem(last=False)
            stats["evictions"] += 1
        return np.array(result, copy=True)

    def auto_memo_info(it, a):
        if a:
            raise EvalError(
                "automemoInfo ورودی نمی‌گیرد: s = automemoInfo()")
        fields = ["hits", "misses", "evictions", "entries",
                  "capacity", "hitRate"]
        calls = stats["hits"] + stats["misses"]
        row = {
            "hits": num(stats["hits"]),
            "misses": num(stats["misses"]),
            "evictions": num(stats["evictions"]),
            "entries": num(len(cache)),
            "capacity": num(stats["capacity"]),
            "hitRate": num(stats["hits"] / calls if calls else 0),
        }
        return StructArray(fields, [[row]])

    def auto_memo_clear(it, a):
        if a:
            raise EvalError(
                "automemoClear ورودی نمی‌گیرد: n = automemoClear()")
        cleared = len(cache)
        cache.clear()
        stats.update(hits=0, misses=0, evictions=0)
        return num(cleared)

    return {
        "automemo": (
            auto_memo,
            "y = automemo(f, x [, 'Capacity', c])\n"
            "یادسپاری خودکار بی‌نیاز از پوشش: نتیجه بر پایهٔ هویت "
            "دستگیره و مقدار ورودی در حافظهٔ مشترک LRU می‌نشیند و "
            "فراخوانی تکراری از هر جا به آن می‌خورد. گنجایش "
            "محدود است (پیش‌فرض ۱۰۲۴) و کم‌کاربردترین ورودی حذف "
            "می‌شود؛ خروجی کپی است تا دست‌کاری صدازننده حافظه را "
            "آلوده نکند.\n"
            "مثال: f = @(x) x^2; y = automemo(f, 3) + "
            "automemo(f, 3)",
            (-1, 1), "سرعت و پروفایل"),
        "automemoInfo": (
            auto_memo_info,
            "s = automemoInfo()\n"
            "آمار یادسپاری خودکار: hits و misses و evictions و "
            "entries و capacity و نرخ برخورد hitRate.\n"
            "مثال: automemoClear(); f = @(x) x^2; "
            "y = automemo(f, 3); s = automemoInfo()",
            (0, 1), "سرعت و پروفایل"),
        "automemoClear": (
            auto_memo_clear,
            "n = automemoClear()\n"
            "حافظهٔ یادسپاری خودکار را خالی و آمار را صفر می‌کند و "
            "شمار ورودی‌های پاک‌شده را برمی‌گرداند.\n"
            "مثال: n = automemoClear()",
            (0, 1), "سرعت و پروفایل"),
    }
