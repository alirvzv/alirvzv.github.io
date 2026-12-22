"""Phase 548: smed -- single-minute exchange of die analysis.

Setup activities with durations, an internal flag (1 = machine must
be stopped, 0 = external) and, optionally, the minutes of each
internal activity converted to external or eliminated.  Returns the
new stopped-machine setup time, the reduction, external load after
conversion and a Pareto ordering of the remaining internal work.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, what):
        a = H["as_array"](v) if not isinstance(v, str) else None
        if a is None or not isinstance(a, np.ndarray) \
                or np.iscomplexobj(a) or a.size == 0 \
                or min(a.shape) != 1:
            raise EvalError(f"smed: {what} باید بردار حقیقی باشد")
        x = np.asarray(a, dtype=float).ravel()
        if not np.all(np.isfinite(x)):
            raise EvalError(f"smed: {what} باید متناهی باشد")
        return x

    def smed(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "smed دو یا سه ورودی می‌خواهد: "
                "[setup, info] = smed(durations, internal, converted)")
        durations = vec(a[0], "مدت فعالیت‌ها")
        internal = vec(a[1], "پرچم داخلی")
        converted = vec(a[2], "دقایق تبدیل‌شده") if len(a) == 3 \
            else np.zeros_like(durations)
        if not (len(durations) == len(internal) == len(converted)):
            raise EvalError("smed: هر سه بردار هم‌طول باشند")
        if np.any(durations < 0):
            raise EvalError("smed: مدت فعالیت منفی نمی‌شود")
        if np.any((internal != 0) & (internal != 1)):
            raise EvalError(
                "smed: پرچم داخلی فقط 1 (داخلی) یا 0 (خارجی) است")
        if np.any(converted < 0) or np.any(converted > durations):
            raise EvalError(
                "smed: دقایق تبدیل‌شده میان صفر و مدت همان فعالیت است")
        if np.any(converted[internal == 0] > 0):
            raise EvalError(
                "smed: تبدیل فقط برای فعالیت داخلی معنا دارد")

        before = float(np.sum(durations[internal == 1]))
        external_before = float(np.sum(durations[internal == 0]))
        moved = float(np.sum(converted))
        after = before - moved
        remaining = np.where(internal == 1, durations - converted, 0.0)
        order = np.argsort(-remaining, kind="stable")
        order = order[remaining[order] > 0]
        pareto_share = np.cumsum(remaining[order]) / after \
            if after > 0 else np.zeros(0)
        fields = ["setupBeforeMin", "setupAfterMin", "convertedMin",
                  "externalBeforeMin", "externalAfterMin",
                  "reductionPct", "internalCount", "externalCount",
                  "paretoOrder", "paretoCumulativeShare",
                  "singleMinute"]
        row = {
            "setupBeforeMin": num(before),
            "setupAfterMin": num(after),
            "convertedMin": num(moved),
            "externalBeforeMin": num(external_before),
            "externalAfterMin": num(external_before + moved),
            "reductionPct": num(100.0 * moved / before
                                if before > 0 else 0.0),
            "internalCount": num(int(np.sum(internal == 1))),
            "externalCount": num(int(np.sum(internal == 0))),
            "paretoOrder": (order + 1).astype(float).reshape(1, -1),
            "paretoCumulativeShare": pareto_share.reshape(1, -1),
            "singleMinute": H["logical_scalar"](after < 10.0),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(after), info])

    return {"smed": (
        smed,
        "[setup, info] = smed(durations, internal, converted)\n"
        "تعویض سریع قالب (SMED): durations مدت فعالیت‌های تعویض، "
        "internal پرچم 1 برای داخلی (ماشین خوابیده) و 0 برای خارجی، "
        "و converted دقایقی از هر فعالیت داخلی که به خارجی تبدیل یا "
        "حذف شده است. setup زمان خواب ماشین پس از تبدیل است و info "
        "زمان پیش و پس، درصد کاهش، بار خارجی پس از تبدیل و ترتیب "
        "پارتوی کار داخلی باقی‌مانده را می‌دهد؛ singleMinute یعنی "
        "تعویض زیر ده دقیقه.\n"
        "مثال: [setup, info] = smed([10 20 5 15], [1 1 0 1], "
        "[4 10 0 0])",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
