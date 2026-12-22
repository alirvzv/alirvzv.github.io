"""Phase 898: circuit breaker (circuitbreaker).

A circuit breaker over a call trace: in the closed state calls
execute and consecutive failures count up; reaching the failure
threshold opens the breaker and later calls are rejected without
executing until the reset timeout has elapsed, when one half-open
trial call decides -- success closes the breaker, failure opens
it again for another timeout.  Result codes are 1 executed
success, 2 executed failure, 0 rejected; states are 0 closed,
1 open, 2 half-open.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vector(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"circuitbreaker: {name} بردار عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(
                    f"circuitbreaker: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(
                f"circuitbreaker: {name} بردار ناتهی است")
        arr = arr.ravel()
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"circuitbreaker: {name} متناهی است")
        return arr

    def circuitbreaker(it, a):
        if len(a) != 4:
            raise EvalError(
                "circuitbreaker چهار ورودی می‌خواهد: "
                "[results, info] = circuitbreaker(times, "
                "outcomes, threshold, timeout)")
        times = vector(a[0], "times")
        outcomes = vector(a[1], "outcomes")
        if times.size != outcomes.size:
            raise EvalError(
                "circuitbreaker: outcomes هم‌طول times است")
        if times.size > 1000000:
            raise EvalError(
                "circuitbreaker: فراخوانی‌ها بیش از اندازه‌اند")
        if np.any(times < 0) or np.any(np.diff(times) < 0):
            raise EvalError(
                "circuitbreaker: times نامنفی و ناکاهشی است")
        if np.any((outcomes != 0) & (outcomes != 1)):
            raise EvalError(
                "circuitbreaker: هر outcome یا 0 (شکست) است یا "
                "1 (موفقیت)")
        try:
            tv = float(H["scalar"](a[2]))
            timeout = float(H["scalar"](a[3]))
        except EvalError:
            raise EvalError(
                "circuitbreaker: threshold و timeout عددند"
            ) from None
        if tv != int(tv) or tv < 1:
            raise EvalError(
                "circuitbreaker: threshold عدد صحیح مثبت است")
        if timeout < 0:
            raise EvalError(
                "circuitbreaker: timeout نامنفی است")
        threshold = int(tv)
        state = 0  # 0 closed, 1 open
        consecutive = 0
        open_until = 0.0
        open_count = 0
        rejected = 0
        successes = 0
        failures = 0
        transitions = []
        results = np.zeros(times.size)
        state_after = np.zeros(times.size)
        for i, (moment, outcome) in enumerate(
                zip(times, outcomes)):
            if state == 1 and moment < open_until:
                results[i] = 0
                rejected += 1
                state_after[i] = 1
                continue
            half_open = state == 1
            if half_open:
                transitions.append([moment, 1, 2])
            if outcome == 1:
                results[i] = 1
                successes += 1
                consecutive = 0
                if half_open:
                    transitions.append([moment, 2, 0])
                state = 0
                state_after[i] = 0
            else:
                results[i] = 2
                failures += 1
                consecutive += 1
                if half_open or consecutive >= threshold:
                    transitions.append(
                        [moment, 2 if half_open else 0, 1])
                    state = 1
                    open_until = moment + timeout
                    open_count += 1
                    state_after[i] = 1
                else:
                    state_after[i] = 0
        fields = ["stateAfter", "transitions", "rejected",
                  "executed", "successes", "failures", "openCount",
                  "finalState", "consecutiveFailures"]
        row = {
            "stateAfter": np.array([state_after]),
            "transitions": np.array(transitions, dtype=float)
            if transitions else np.zeros((0, 3)),
            "rejected": num(rejected),
            "executed": num(successes + failures),
            "successes": num(successes),
            "failures": num(failures),
            "openCount": num(open_count),
            "finalState": num(state),
            "consecutiveFailures": num(consecutive),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [np.array([results]), info])

    return {
        "circuitbreaker": (
            circuitbreaker,
            "[results, info] = circuitbreaker(times, outcomes, "
            "threshold, timeout)\n"
            "قطع‌کنندهٔ مدار بر رد فراخوانی‌ها: در حالت بسته "
            "فراخوانی اجرا و شکست‌های پیاپی شمرده می‌شود؛ رسیدن به "
            "threshold مدار را باز می‌کند و فراخوانی‌های بعدی تا "
            "گذشت timeout بی‌اجرا رد می‌شوند، سپس یک فراخوانی "
            "آزمایشی نیمه‌باز تصمیم می‌گیرد: موفقیت مدار را "
            "می‌بندد و شکست آن را برای timeout دیگری باز می‌کند. "
            "کد نتیجه 1 موفقیت اجراشده، 2 شکست اجراشده و 0 ردشده "
            "است؛ حالت‌ها 0 بسته، 1 باز و 2 نیمه‌باز و transitions "
            "سطرهای [زمان از به] است.\n"
            "مثال: [results, info] = circuitbreaker([0 1 2 10], "
            "[0 0 1 1], 2, 5)",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
