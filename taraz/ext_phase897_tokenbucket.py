"""Phase 897: token bucket rate limiter (tokenbucket).

A token bucket that starts full, refills continuously at the
given rate up to capacity, and admits a request when the bucket
holds at least its cost.  Rejected requests report the exact
wait until enough tokens accumulate (Inf when the cost exceeds
capacity or the refill rate is zero), so burst allowance and
sustained rate are both visible in one trace.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vector(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"tokenbucket: {name} بردار عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"tokenbucket: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(f"tokenbucket: {name} بردار ناتهی است")
        arr = arr.ravel()
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"tokenbucket: {name} متناهی است")
        return arr

    def scalar_of(value, name):
        try:
            return float(H["scalar"](value))
        except EvalError:
            raise EvalError(
                f"tokenbucket: {name} عدد اسکالر است") from None

    def tokenbucket(it, a):
        if not 3 <= len(a) <= 4:
            raise EvalError(
                "tokenbucket سه یا چهار ورودی می‌خواهد: "
                "[allowed, info] = tokenbucket(capacity, rate, "
                "times, costs)")
        capacity = scalar_of(a[0], "capacity")
        rate = scalar_of(a[1], "rate")
        if capacity <= 0:
            raise EvalError("tokenbucket: capacity مثبت است")
        if rate < 0:
            raise EvalError("tokenbucket: rate نامنفی است")
        times = vector(a[2], "times")
        if times.size > 1000000:
            raise EvalError("tokenbucket: درخواست‌ها بیش از اندازه‌اند")
        if np.any(times < 0) or np.any(np.diff(times) < 0):
            raise EvalError(
                "tokenbucket: times نامنفی و ناکاهشی است")
        if len(a) == 4:
            costs = vector(a[3], "costs")
            if costs.size != times.size:
                raise EvalError(
                    "tokenbucket: costs هم‌طول times است")
        else:
            costs = np.ones(times.size)
        if np.any(costs <= 0):
            raise EvalError("tokenbucket: هر هزینه مثبت است")
        tokens = capacity
        previous = None
        allowed = np.zeros(times.size)
        tokens_after = np.zeros(times.size)
        wait_times = np.zeros(times.size)
        for i, (moment, cost) in enumerate(zip(times, costs)):
            if previous is not None:
                tokens = min(capacity,
                             tokens + rate * (moment - previous))
            previous = moment
            if tokens >= cost - 1e-12:
                tokens = max(0.0, tokens - cost)
                allowed[i] = 1
            elif cost > capacity or rate == 0:
                wait_times[i] = math.inf
            else:
                wait_times[i] = (cost - tokens) / rate
            tokens_after[i] = tokens
        accepted = int(allowed.sum())
        fields = ["tokensAfter", "waitTimes", "accepted",
                  "rejected", "finalTokens", "acceptanceRate",
                  "capacity", "rate"]
        row = {
            "tokensAfter": np.array([tokens_after]),
            "waitTimes": np.array([wait_times]),
            "accepted": num(accepted),
            "rejected": num(times.size - accepted),
            "finalTokens": num(tokens),
            "acceptanceRate": num(accepted / times.size),
            "capacity": num(capacity),
            "rate": num(rate),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [np.array([allowed]), info])

    return {
        "tokenbucket": (
            tokenbucket,
            "[allowed, info] = tokenbucket(capacity, rate, times, "
            "costs)\n"
            "محدودکنندهٔ نرخ سطل نشانه: سطل پر آغاز می‌شود، با نرخ "
            "rate پیوسته تا capacity پر می‌شود و درخواستی را "
            "می‌پذیرد که نشانه‌های سطل دست‌کم هزینه‌اش (costs، "
            "پیش‌فرض یک) باشد؛ times زمان رسیدن درخواست‌هاست. "
            "allowed پذیرش هر درخواست است و info نشانه‌های پس از "
            "هر درخواست و انتظار دقیق درخواست‌های ردشده تا انباشت "
            "نشانهٔ کافی را دارد (هزینهٔ بیش از capacity یا نرخ "
            "صفر انتظار بی‌نهایت می‌دهد).\n"
            "مثال: [allowed, info] = tokenbucket(5, 1, "
            "[0 0 0 0 0 0 2 2])",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
