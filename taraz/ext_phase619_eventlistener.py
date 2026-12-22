"""Phase 619: events and listeners, inspected and managed in bulk.

The core has addlistener/notify; this phase adds the MATLAB events()
listing plus listener introspection (listeners / listenerCount) and
bulk management (clearListeners / setListenersEnabled) over the
interpreter's listener registry, in registration order.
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

    def resolve_class(it, v, fname):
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
                        "struct", "function_handle", "table"):
                return None
            raise EvalError(f"{fname}: کلاس '{name}' تعریف نشده است")
        return None

    def events(it, a):
        if len(a) != 1:
            raise EvalError("events یک ورودی می‌خواهد: events(obj)")
        cls = resolve_class(it, a[0], "events")
        if cls is None:
            return CellArray([])
        return cellstr(cls.events.keys())

    def need_object(fname, v):
        if type(v).__name__ != "ClassObject":
            raise EvalError(
                f"{fname}: شیء handle می‌خواهد: {fname}(obj[, 'Event'])")
        if not v.cls.handle:
            raise EvalError(
                f"{fname}: کلاس {v.cls.name} دسته‌ای نیست و رویداد "
                "نمی‌گیرد (classdef X < handle)")
        return v

    def event_filter(fname, obj, a, index):
        if len(a) <= index:
            return None
        name = text_of(a[index])
        if name is None or name not in obj.cls.events:
            raise EvalError(
                f"{fname}: کلاس {obj.cls.name} رویداد {name!r} ندارد؛ "
                "رویدادها: " + (", ".join(obj.cls.events) or "هیچ"))
        return name

    def matching(it, obj, event):
        """Registered listeners whose source is an element of obj,
        in registration order."""
        elem_ids = {id(d) for row in obj.data for d in row}
        out = []
        for listener in it._listeners:
            fields = listener.data[0][0]
            src = fields["Source"]
            if type(src).__name__ != "ClassObject" or not src.data \
                    or id(src.data[0][0]) not in elem_ids:
                continue
            if event is not None and fields["EventName"] != event:
                continue
            out.append(listener)
        return out

    def listeners(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "listeners یک یا دو ورودی می‌خواهد: "
                "listeners(obj[, 'Event'])")
        obj = need_object("listeners", a[0])
        event = event_filter("listeners", obj, a, 1)
        fields = ["EventName", "Enabled", "SourceClass", "Callback",
                  "Listener"]
        rows = []
        for listener in matching(it, obj, event):
            f = listener.data[0][0]
            rows.append({
                "EventName": f["EventName"],
                "Enabled": f["Enabled"],
                "SourceClass": f["Source"].cls.qualified_name,
                "Callback": f["Callback"],
                "Listener": listener,
            })
        return StructArray(fields, [[r] for r in rows])

    def listener_count(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "listenerCount یک یا دو ورودی می‌خواهد: "
                "listenerCount(obj[, 'Event'])")
        obj = need_object("listenerCount", a[0])
        event = event_filter("listenerCount", obj, a, 1)
        return num(len(matching(it, obj, event)))

    def clear_listeners(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "clearListeners یک یا دو ورودی می‌خواهد: "
                "n = clearListeners(obj[, 'Event'])")
        obj = need_object("clearListeners", a[0])
        event = event_filter("clearListeners", obj, a, 1)
        doomed = matching(it, obj, event)
        doomed_ids = {id(x) for x in doomed}
        it._listeners = [x for x in it._listeners
                         if id(x) not in doomed_ids]
        for listener in doomed:
            # same invalidation delete(l) performs in the core
            elem = listener.data[0][0]
            it._deleted_handles[id(elem)] = elem
        return num(len(doomed))

    def set_listeners_enabled(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "setListenersEnabled دو یا سه ورودی می‌خواهد: "
                "n = setListenersEnabled(obj, tf[, 'Event'])")
        obj = need_object("setListenersEnabled", a[0])
        flag = a[1]
        if type(flag).__name__ != "ndarray" or flag.size != 1:
            raise EvalError(
                "setListenersEnabled: tf اسکالر منطقی یا عددی است")
        enabled = bool(flag.ravel()[0])
        event = event_filter("setListenersEnabled", obj, a, 2)
        hit = matching(it, obj, event)
        for listener in hit:
            listener.data[0][0]["Enabled"] = \
                H["logical_scalar"](enabled)
        return num(len(hit))

    demo = ("classdef Bell < handle; events; Rang; end; end; "
            "b = Bell(); l = addlistener(b, 'Rang', @(s, e) disp(1)); ")
    return {
        "events": (
            events,
            "c = events(obj)  یا  c = events('Bell')\n"
            "نام رویدادهای کلاس به ترتیب اعلان در سلول ستونی؛ برای نوع "
            "پایه سلول تهی است.\n"
            f"مثال: {demo}c = events(b)",
            (1, 1), "کلاس و شیء"),
        "listeners": (
            listeners,
            "t = listeners(obj)  یا  t = listeners(obj, 'Rang')\n"
            "شنونده‌های ثبت‌شدهٔ این شیء به ترتیب ثبت در ساختار ستونی: "
            "EventName و Enabled و SourceClass و Callback و خود "
            "Listener (برای delete یا خاموش‌کردن تکی).\n"
            f"مثال: {demo}t = listeners(b)",
            (-1, 1), "کلاس و شیء"),
        "listenerCount": (
            listener_count,
            "n = listenerCount(obj)  یا  n = listenerCount(obj, 'Rang')\n"
            "شمار شنونده‌های ثبت‌شدهٔ این شیء، همه یا فقط یک رویداد.\n"
            f"مثال: {demo}n = listenerCount(b, 'Rang')",
            (-1, 1), "کلاس و شیء"),
        "clearListeners": (
            clear_listeners,
            "n = clearListeners(obj)  یا  n = clearListeners(obj, 'Rang')\n"
            "همهٔ شنونده‌های این شیء (یا یک رویداد) را حذف و نامعتبر "
            "می‌کند و شمار حذف‌شده را برمی‌گرداند؛ شنوندهٔ شیءهای دیگر "
            "دست‌نخورده می‌ماند.\n"
            f"مثال: {demo}n = clearListeners(b)",
            (-1, 1), "کلاس و شیء"),
        "setListenersEnabled": (
            set_listeners_enabled,
            "n = setListenersEnabled(obj, tf)  یا  "
            "n = setListenersEnabled(obj, tf, 'Rang')\n"
            "شنونده‌های این شیء (یا یک رویداد) را یکجا روشن یا خاموش "
            "می‌کند و شمار آن‌ها را برمی‌گرداند؛ شنوندهٔ خاموش در notify "
            "اجرا نمی‌شود ولی ثبتش می‌ماند.\n"
            f"مثال: {demo}n = setListenersEnabled(b, false)",
            (-1, 1), "کلاس و شیء"),
    }
