"""Phase 173: timer (manual execution, no background thread).

A timer is a struct carrying an Id; the live state (running flag,
task count, callback handle) sits in a module registry keyed by
that Id, so copies of the struct all see the same timer, like a
MATLAB handle object. Nothing runs on its own: timerrun executes
the callback once, by hand -- no thread can leak or fire late.
"""
import itertools
import time

_REGISTRY = {}
_IDS = itertools.count(1)


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    text_of = H["text_of"]

    def snapshot(state):
        return StructArray(
            ["Id", "Name", "Period", "TimerFcn", "Running",
             "TasksExecuted", "LastResult"],
            [[{"Id": np.array([[float(state["id"])]]),
               "Name": state["name"],
               "Period": np.array([[state["period"]]]),
               "TimerFcn": state["fcn"] if state["fcn"] is not None
               else H["empty_array"](),
               "Running": "on" if state["running"] else "off",
               "TasksExecuted":
                   np.array([[float(state["tasks"])]]),
               "LastResult": state["last"]}]])

    def state_of(name, v):
        if not isinstance(v, StructArray) or v.size != 1 \
                or "Id" not in v.fields:
            raise EvalError(
                f"{name} تایمر می‌خواهد: t = timer(...); "
                f"{name}(t)")
        tid = int(H["scalar"](v.data[0][0]["Id"]))
        state = _REGISTRY.get(tid)
        if state is None:
            raise EvalError(
                f"{name}: این تایمر حذف شده یا ناشناخته است")
        return state

    def timer(it, a):
        opts = H["name_value"](
            "timer", a, ["TimerFcn", "Period", "Name"])
        period = 1.0
        if "Period" in opts:
            period = float(H["scalar"](opts["Period"]))
            if not period > 0:
                raise EvalError("timer: Period باید مثبت باشد")
        name = ""
        if "Name" in opts:
            if text_of(opts["Name"]) is None:
                raise EvalError("timer: Name رشته است")
            name = text_of(opts["Name"])
        fcn = opts.get("TimerFcn")
        if fcn is not None and not hasattr(fcn, "params") \
                and not hasattr(fcn, "name"):
            raise EvalError(
                "timer: TimerFcn دستگیرهٔ تابع است: "
                "'TimerFcn', @(t, e) disp('tick')")
        tid = next(_IDS)
        state = {"id": tid, "name": name or f"timer-{tid}",
                 "period": period, "fcn": fcn, "running": False,
                 "tasks": 0, "last": H["empty_array"](),
                 "created": time.time()}
        _REGISTRY[tid] = state
        return snapshot(state)

    def timerstart(it, a):
        if len(a) != 1:
            raise EvalError("timerstart یک تایمر می‌خواهد")
        state = state_of("timerstart", a[0])
        if state["running"]:
            raise EvalError(
                f"timerstart: تایمر '{state['name']}' هم‌اکنون "
                "در حال اجراست")
        state["running"] = True
        return snapshot(state)

    def timerstop(it, a):
        if len(a) != 1:
            raise EvalError("timerstop یک تایمر می‌خواهد")
        state = state_of("timerstop", a[0])
        if not state["running"]:
            raise EvalError(
                f"timerstop: تایمر '{state['name']}' در حال "
                "اجرا نیست")
        state["running"] = False
        return snapshot(state)

    def timerrun(it, a):
        if len(a) != 1:
            raise EvalError("timerrun یک تایمر می‌خواهد")
        state = state_of("timerrun", a[0])
        if not state["running"]:
            raise EvalError(
                "timerrun: نخست timerstart(t) را صدا بزن؛ "
                "تایمر متوقف callback اجرا نمی‌کند")
        if state["fcn"] is None:
            raise EvalError(
                "timerrun: این تایمر TimerFcn ندارد")
        event = StructArray(
            ["Type", "Data"],
            [[{"Type": "TimerFcn",
               "Data": StructArray(
                   ["time"], [[{"time":
                                 np.array([[time.time()]])}]])}]])
        result = it.call_handle(
            state["fcn"], [snapshot(state), event], 1)
        state["tasks"] += 1
        state["last"] = result if result is not None \
            else H["empty_array"]()
        return snapshot(state)

    def timerstatus(it, a):
        if len(a) != 1:
            raise EvalError("timerstatus یک تایمر می‌خواهد")
        state = state_of("timerstatus", a[0])
        return StructArray(
            ["Name", "Running", "Period", "TasksExecuted",
             "HasTimerFcn"],
            [[{"Name": state["name"],
               "Running": "on" if state["running"] else "off",
               "Period": np.array([[state["period"]]]),
               "TasksExecuted":
                   np.array([[float(state["tasks"])]]),
               "HasTimerFcn":
                   H["logical_scalar"](state["fcn"] is not None)}]])

    def timerdelete(it, a):
        if len(a) != 1:
            raise EvalError("timerdelete یک تایمر می‌خواهد")
        state = state_of("timerdelete", a[0])
        del _REGISTRY[state["id"]]
        return H["logical_scalar"](True)

    cat = "فایل و زمان"
    return {
        "timer": (timer,
                  "t = timer('TimerFcn', @(t, e) disp('tick'), 'Period', 1, 'Name', 'x')\n"
                  "تایمر می‌سازد؛ نخ پس‌زمینه ندارد و خودبه‌خود آتش نمی‌شود: با timerstart روشن، با timerrun دستی یک بار callback اجرا و با timerstop خاموش می‌شود. Period فقط برچسب دوره است.\n"
                  "مثال: t = timer('TimerFcn', @(t, e) 42, 'Period', 0.5)",
                  (-1, 1), cat),
        "timerstart": (timerstart,
                       "t = timerstart(t)\n"
                       "تایمر را روشن می‌کند (Running برابر 'on')؛ روشن‌کردن تایمر روشن خطاست.\n"
                       "مثال: t = timerstart(timer('TimerFcn', @(t, e) 1))",
                       (1, 1), cat),
        "timerstop": (timerstop,
                      "t = timerstop(t)\n"
                      "تایمر روشن را خاموش می‌کند؛ خاموش‌کردن تایمر خاموش خطاست.\n"
                      "مثال: t = timer('TimerFcn', @(t, e) 1); t = timerstart(t); t = timerstop(t)",
                      (1, 1), cat),
        "timerrun": (timerrun,
                     "t = timerrun(t)\n"
                     "callback تایمر روشن را دستی یک بار اجرا می‌کند، TasksExecuted را یکی می‌افزاید و خروجی callback را در LastResult می‌نشاند؛ callback دو ورودی (t, event) می‌گیرد.\n"
                     "مثال: t = timerstart(timer('TimerFcn', @(t, e) 42)); t = timerrun(t)",
                     (1, 1), cat),
        "timerstatus": (timerstatus,
                        "s = timerstatus(t)\n"
                        "وضعیت زندهٔ تایمر را برمی‌گرداند: Name و Running و Period و TasksExecuted و HasTimerFcn.\n"
                        "مثال: s = timerstatus(timer('Name', 'job'))",
                        (1, 1), cat),
        "timerdelete": (timerdelete,
                        "ok = timerdelete(t)\n"
                        "تایمر را از ثبت حذف می‌کند؛ پس از آن هر کار با آن خطای روشن است.\n"
                        "مثال: ok = timerdelete(timer())",
                        (1, 1), cat),
    }
