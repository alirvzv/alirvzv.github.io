"""Phase 815: frequencyresponse -- grid frequency after a loss.

frequencyresponse(loss, params, duration, dt, uflsThreshold):
loss is the per-unit generation lost (negative = surplus),
params = [H D R Tg f0] with inertia constant H s, load damping
D, governor droop R (Inf = no governor), turbine time constant
Tg s and nominal frequency f0 (optional, default 50).  The swing
equation 2H d(df)/dt = -loss - D df + dPm with first-order
governor/turbine Tg d(dPm)/dt = -dPm - df/R is integrated by
fixed-step RK4.  Reports RoCoF, nadir, steady state
df = -loss/(D + 1/R), settling time to a 0.02 Hz band and the
first crossing of an optional under-frequency load-shedding
threshold (-1 when never crossed).
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def frequencyresponse(it, a):
        if not 2 <= len(a) <= 5:
            raise EvalError(
                "frequencyresponse دو تا پنج ورودی می‌خواهد: "
                "[traj, info] = frequencyresponse(loss, params, "
                "duration, dt, uflsThreshold)")
        try:
            loss = float(H["scalar"](a[0]))
            params = np.asarray(H["as_array"](a[1]), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError("frequencyresponse: ورودی‌ها "
                            "عددی‌اند") from None
        if not math.isfinite(loss) or abs(loss) > 2:
            raise EvalError("frequencyresponse: loss کسری از "
                            "توان پایه در [-2, 2] است (مثبت یعنی "
                            "از دست رفتن تولید)")
        if params.size not in (4, 5) or min(params.shape) != 1:
            raise EvalError(
                "frequencyresponse: params یعنی [H D R Tg] و "
                "f0 اختیاری پنجم است (R می‌تواند Inf باشد)")
        vals = list(params.ravel()) + [50.0]
        inertia, damping, droop, t_gov, f0 = vals[:5]
        if not math.isfinite(inertia) or inertia <= 0 \
                or not math.isfinite(damping) or damping < 0 \
                or droop <= 0 or not math.isfinite(t_gov) \
                or t_gov <= 0 or not math.isfinite(f0) or f0 <= 0:
            raise EvalError(
                "frequencyresponse: H و Tg و f0 مثبت، D نامنفی و "
                "R مثبت یا Inf است")
        duration, dt, ufls = 30.0, 0.01, None
        opts = [duration, dt, ufls]
        names = ["duration", "dt", "uflsThreshold"]
        for k, v in enumerate(a[2:]):
            try:
                opts[k] = float(H["scalar"](v))
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    f"frequencyresponse: {names[k]} اسکالر است") \
                    from None
        duration, dt, ufls = opts
        if not math.isfinite(duration) or not 0 < duration <= 600 \
                or not math.isfinite(dt) or not 0 < dt <= 1 \
                or duration / dt > 200000:
            raise EvalError(
                "frequencyresponse: duration در (0, 600] ثانیه و "
                "dt در (0, 1] است")
        if ufls is not None and (not math.isfinite(ufls)
                                 or ufls <= 0):
            raise EvalError("frequencyresponse: آستانهٔ UFLS "
                            "فرکانس مثبت Hz است")
        gov_gain = 0.0 if math.isinf(droop) else 1.0 / droop

        def deriv(state):
            df, dpm = state
            return np.array([
                (-loss - damping * df + dpm) / (2 * inertia),
                (-dpm - gov_gain * df) / t_gov])

        steps = int(round(duration / dt))
        times = np.linspace(0.0, steps * dt, steps + 1)
        freq = np.empty(steps + 1)
        state = np.zeros(2)
        freq[0] = f0
        for k in range(steps):
            k1 = deriv(state)
            k2 = deriv(state + 0.5 * dt * k1)
            k3 = deriv(state + 0.5 * dt * k2)
            k4 = deriv(state + dt * k3)
            state = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            freq[k + 1] = f0 * (1 + state[0])
        rocof = -loss * f0 / (2 * inertia)
        if loss >= 0:
            nadir_idx = int(np.argmin(freq))
        else:
            nadir_idx = int(np.argmax(freq))
        denom = damping + gov_gain
        if denom > 0:
            steady = f0 * (1 - loss / denom)
            reached = 1.0
        else:
            steady = float(freq[-1])
            reached = 0.0
        outside = np.where(np.abs(freq - steady) > 0.02)[0]
        settling = float(times[outside[-1]]) if len(outside) \
            and reached else (0.0 if reached else duration)
        ufls_time = -1.0
        if ufls is not None:
            below = np.where(freq < ufls)[0]
            if len(below):
                ufls_time = float(times[below[0]])
        traj = np.column_stack([times, freq])
        row = {
            "rocofHzPerSec": num(rocof),
            "nadirHz": num(freq[nadir_idx]),
            "nadirTime": num(times[nadir_idx]),
            "steadyStateHz": num(steady),
            "steadyStateReached": num(reached),
            "settlingTime": num(settling),
            "finalHz": num(freq[-1]),
            "uflsTime": num(ufls_time),
        }
        info = StructArray(list(row.keys()), [[row]])
        return multi_out(it, [traj, info])

    return {
        "frequencyresponse": (
            frequencyresponse,
            "[traj, info] = frequencyresponse(loss, params, "
            "duration, dt, uflsThreshold)\n"
            "پاسخ فرکانسی شبکه پس از از دست رفتن تولید: loss کسر "
            "پریونیت تولید ازدست‌رفته (منفی یعنی مازاد) و params "
            "یعنی [H D R Tg] با ثابت اینرسی H ثانیه، میرایی بار "
            "D، افت گاورنر R (Inf یعنی بی‌گاورنر) و ثابت زمانی "
            "توربین Tg است و f0 اختیاری پنجم (پیش‌فرض ۵۰) است. "
            "معادلهٔ نوسان با گاورنر مرتبهٔ یک با RK4 گام ثابت "
            "حل می‌شود؛ duration پیش‌فرض ۳۰ ثانیه و dt پیش‌فرض "
            "۰٫۰۱ است. traj ستون‌های [زمان، فرکانس Hz] و info نرخ "
            "تغییر آغازین RoCoF، حضیض و زمانش، فرکانس ماندگار "
            "f0*(1-loss/(D+1/R))، زمان نشست در نوار ۰٫۰۲ Hz و "
            "زمان گذر از آستانهٔ حذف بار فرکانسی اختیاری را "
            "می‌دهد (‎-۱ یعنی هرگز).\n"
            "مثال: [traj, info] = frequencyresponse(0.1, "
            "[5 1 0.05 5 50], 30, 0.01, 49)",
            (-1, 2), "انرژی و محیط‌زیست"),
    }
