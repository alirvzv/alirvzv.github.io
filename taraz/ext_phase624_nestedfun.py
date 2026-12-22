"""Phase 624: nested functions and closures, inspected and built.

closureInfo / sharedVariables expose what a nested-function handle
shares with its enclosing workspace (live values, not snapshots),
setSharedVariable writes through that sharing, isClosure classifies
handles, and makeCounter builds the canonical closure counter as
three handles (increment/get/reset) over one shared state.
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

    def is_handle(v):
        return type(v).__name__ == "FunctionHandle"

    def need_handle(fname, v):
        if not is_handle(v):
            raise EvalError(f"{fname}: دستگیرهٔ تابع می‌خواهد")
        return v

    CONSTANTS = {"pi", "true", "false", "inf", "Inf", "nan", "NaN",
                 "i", "j", "nargin", "nargout"}

    def user_captures(handle):
        return {k: v for k, v in handle.captured.items()
                if k not in CONSTANTS and not k.startswith("__taraz")}

    def shared_values(handle):
        if handle.nested is not None:
            out = {}
            for name in sorted(handle.nested.shared):
                try:
                    out[name] = handle.nested.parent_scope[name]
                except KeyError:
                    pass
            return out
        if handle.name is None:
            return user_captures(handle)
        return {}

    def closure_type(handle):
        if handle.nested is not None:
            return "nested"
        if handle.name is not None:
            return "named"
        return "anonymous"

    def closure_info(it, a):
        if len(a) != 1:
            raise EvalError(
                "closureInfo یک دستگیره می‌خواهد: info = closureInfo(f)")
        handle = need_handle("closureInfo", a[0])
        values = shared_values(handle)
        if handle.nested is not None:
            name = handle.nested.name
            siblings = sorted(handle.nested.siblings)
            nin, nout = len(handle.nested.params), \
                len(handle.nested.outputs)
            shared_names = sorted(handle.nested.shared)
        elif handle.name is not None:
            name, siblings = handle.name, []
            shared_names = []
            try:
                nin = it.declared_arity(handle, "nargin")
                nout = it.declared_arity(handle, "nargout")
            except Exception:
                nin = nout = -1
        else:
            name, siblings = "", []
            shared_names = sorted(values)
            nin = len(handle.params)
            nout = 1
        fields = ["Type", "FunctionName", "IsClosure", "SharedNames",
                  "SharedValues", "SiblingNames", "NumInputs",
                  "NumOutputs"]
        row = {
            "Type": closure_type(handle),
            "FunctionName": name,
            "IsClosure": H["logical_scalar"](
                handle.nested is not None or bool(values)),
            "SharedNames": cellstr(shared_names),
            "SharedValues": StructArray(
                list(values), [[dict(values)]]) if values
                else StructArray([], [[]]),
            "SiblingNames": cellstr(siblings),
            "NumInputs": num(nin),
            "NumOutputs": num(nout),
        }
        return StructArray(fields, [[row]])

    def shared_variables(it, a):
        if len(a) != 1:
            raise EvalError(
                "sharedVariables یک دستگیره می‌خواهد: "
                "s = sharedVariables(f)")
        handle = need_handle("sharedVariables", a[0])
        values = shared_values(handle)
        return StructArray(list(values), [[dict(values)]]) if values \
            else StructArray([], [[]])

    def set_shared_variable(it, a):
        if len(a) != 3 or text_of(a[1]) is None:
            raise EvalError(
                "setSharedVariable سه ورودی می‌خواهد: "
                "setSharedVariable(f, 'name', value)")
        handle = need_handle("setSharedVariable", a[0])
        name = text_of(a[1])
        if handle.nested is None:
            raise EvalError(
                "setSharedVariable: فقط دستگیرهٔ تابع تو‌در‌تو فضای "
                "مشترک زنده دارد؛ تابع بی‌نام متغیر را با مقدار "
                "می‌گیرد و نوشتن در آن معنا ندارد")
        defn = handle.nested
        if name not in defn.shared and name not in defn.parent_scope:
            raise EvalError(
                f"setSharedVariable: متغیر '{name}' در فضای مشترک "
                f"تابع {defn.name} نیست؛ مشترک‌ها: "
                + (", ".join(sorted(defn.shared)) or "هیچ"))
        defn.parent_scope[name] = a[2]
        return H["logical_scalar"](True)

    def is_closure(it, a):
        if len(a) != 1:
            raise EvalError("isClosure یک دستگیره می‌خواهد: isClosure(f)")
        handle = need_handle("isClosure", a[0])
        return H["logical_scalar"](
            handle.nested is not None or bool(user_captures(handle)))

    # ---- makeCounter -------------------------------------------------
    counters = {}  # id -> {value, initial, step}
    counter_seq = [0]

    def make_handle(it, source, injected):
        saved = {}
        for key, val in injected.items():
            saved[key] = it.env[key] if key in it.env else None
            it.env[key] = val
        try:
            return it.call_named("eval", [source], 1)
        finally:
            for key, old in saved.items():
                if old is None:
                    try:
                        del it.env[key]
                    except KeyError:
                        pass
                else:
                    it.env[key] = old

    def make_counter(it, a):
        if len(a) > 2:
            raise EvalError(
                "makeCounter حداکثر دو ورودی می‌خواهد: "
                "[inc, get, reset] = makeCounter(initial, step)")
        initial = float(H["scalar"](a[0])) if a else 0.0
        step = float(H["scalar"](a[1])) if len(a) == 2 else 1.0
        counter_seq[0] += 1
        cid = counter_seq[0]
        counters[cid] = {"value": initial, "initial": initial,
                         "step": step}
        inc = make_handle(
            it, "@(varargin) counterCall(__tarazCounterId, 'inc', "
                "varargin{:})", {"__tarazCounterId": num(cid)})
        get = make_handle(
            it, "@() counterCall(__tarazCounterId, 'get')",
            {"__tarazCounterId": num(cid)})
        reset = make_handle(
            it, "@() counterCall(__tarazCounterId, 'reset')",
            {"__tarazCounterId": num(cid)})
        return H["multi_out"](it, [inc, get, reset])

    def counter_call(it, a):
        if len(a) < 2 or text_of(a[1]) is None:
            raise EvalError(
                "counterCall موتور makeCounter است؛ مستقیم صدا زده "
                "نمی‌شود")
        cid = int(H["scalar"](a[0]))
        state = counters.get(cid)
        if state is None:
            raise EvalError("counterCall: این شمارنده شناخته نیست")
        action = text_of(a[1])
        if action == "inc":
            if len(a) > 3:
                raise EvalError("inc حداکثر یک ورودی می‌گیرد: inc(delta)")
            delta = float(H["scalar"](a[2])) if len(a) == 3 \
                else state["step"]
            state["value"] += delta
            return num(state["value"])
        if action == "get":
            return num(state["value"])
        if action == "reset":
            state["value"] = state["initial"]
            return num(state["value"])
        raise EvalError(f"counterCall: کنش '{action}' شناخته نیست")

    demo = ("function f = make(); c = 0; "
            "function y = inc(); c = c+1; y = c; end; f = @inc; end; "
            "g = make(); ")
    return {
        "closureInfo": (
            closure_info,
            "info = closureInfo(f)\n"
            "بازتاب بستار: Type (nested/anonymous/named)، نام تابع، "
            "IsClosure، نام و مقدار زندهٔ متغیرهای مشترک "
            "(SharedNames/SharedValues)، نام تابع‌های خواهر و شمار "
            "ورودی و خروجی. مقدار مشترک تابع تو‌در‌تو زنده خوانده "
            "می‌شود، نه عکس لحظهٔ ساخت.\n"
            f"مثال: {demo}info = closureInfo(g)",
            (1, 1), "تابع"),
        "sharedVariables": (
            shared_variables,
            "s = sharedVariables(f)\n"
            "متغیرهای مشترک بستار در یک ساختار: برای تابع تو‌در‌تو "
            "مقدارهای زندهٔ فضای والد و برای بی‌نام مقدارهای "
            "گرفته‌شده هنگام ساخت.\n"
            f"مثال: {demo}g(); s = sharedVariables(g)",
            (1, 1), "تابع"),
        "setSharedVariable": (
            set_shared_variable,
            "ok = setSharedVariable(f, 'c', 100)\n"
            "در متغیر مشترک تابع تو‌در‌تو می‌نویسد؛ فراخوانی بعدی و "
            "تابع‌های خواهر همان مقدار را می‌بینند. برای تابع بی‌نام "
            "خطاست، چون گرفتنش با مقدار است.\n"
            f"مثال: {demo}setSharedVariable(g, 'c', 41); y = g()",
            (3, 1), "تابع"),
        "isClosure": (
            is_closure,
            "tf = isClosure(f)\n"
            "آیا دستگیره بستار است: تابع تو‌در‌تو همیشه و تابع بی‌نام "
            "وقتی متغیری از فضای سازنده گرفته باشد.\n"
            f"مثال: {demo}tf = isClosure(g)",
            (1, 1), "تابع"),
        "makeCounter": (
            make_counter,
            "[inc, get, reset] = makeCounter(initial, step)\n"
            "شمارندهٔ بستاری: سه دستگیره روی یک حالت مشترک؛ inc() گام "
            "را می‌افزاید و مقدار تازه را می‌دهد، inc(delta) دلتا را، "
            "get() مقدار کنونی و reset() بازگشت به initial است. "
            "پیش‌فرض‌ها initial=0 و step=1 و هر شمارنده مستقل است.\n"
            "مثال: [inc, get, reset] = makeCounter(10, 5); "
            "y = inc() + inc()",
            (-1, 3), "تابع"),
        "counterCall": (
            counter_call,
            "y = counterCall(id, 'inc')\n"
            "موتور درونی makeCounter است و مستقیم صدا زده نمی‌شود.\n"
            "مثال: [inc, get, reset] = makeCounter(); y = inc()",
            (-1, 1), "تابع"),
    }
