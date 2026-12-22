"""Phase 807: windturbine -- turbine power curve and Weibull AEP.

windturbine(v, params, weibull, rho) with params =
[Prated_kW vCutIn vRated vCutOut diameter_m].  Below cut-in and
at/above cut-out power is zero, between rated and cut-out it is
Prated, and in between it follows the cubic interpolation
Prated (v^3 - vCutIn^3)/(vRated^3 - vCutIn^3).  Air density
(default 1.225) corrects the cubic region through the equivalent
speed v (rho/1.225)^(1/3).  With Weibull [k c] the annual energy
production integrates the curve against the Weibull pdf.  A rated
Cp above the Betz limit 0.593 at standard density is rejected as
physically impossible.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def windturbine(it, a):
        if not 2 <= len(a) <= 4:
            raise EvalError(
                "windturbine دو تا چهار ورودی می‌خواهد: "
                "[P, info] = windturbine(v, params, weibull, rho)")
        try:
            v = np.asarray(H["as_array"](a[0]), dtype=float)
            params = np.asarray(H["as_array"](a[1]), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError("windturbine: ورودی‌ها عددی‌اند") \
                from None
        if v.size == 0 or min(v.shape) != 1 \
                or not np.all(np.isfinite(v)) or np.any(v < 0):
            raise EvalError("windturbine: v بردار سرعت باد نامنفی "
                            "(m/s) است")
        v = v.ravel()
        if v.size > 100000:
            raise EvalError("windturbine: سری بیش از ۱۰۰۰۰۰ نقطه "
                            "پذیرفته نیست")
        if params.size != 5 or min(params.shape) != 1 \
                or not np.all(np.isfinite(params)):
            raise EvalError(
                "windturbine: params بردار [توان نامی kW، سرعت "
                "آغاز، سرعت نامی، سرعت قطع، قطر روتور m] است")
        p_rated, v_ci, v_r, v_co, diam = params.ravel()
        if p_rated <= 0 or diam <= 0 or not 0 <= v_ci < v_r < v_co:
            raise EvalError(
                "windturbine: توان و قطر مثبت و "
                "0 <= vCutIn < vRated < vCutOut است")
        area = math.pi * (diam / 2) ** 2
        cp_rated = (p_rated * 1000.0
                    / (0.5 * 1.225 * area * v_r ** 3))
        if cp_rated > 0.593:
            raise EvalError(
                f"windturbine: Cp نامی {cp_rated:.3f} از حد بتز "
                "۰٫۵۹۳ بیشتر است؛ چنین توربینی ناممکن است")
        weibull = None
        if len(a) >= 3:
            try:
                w = np.asarray(H["as_array"](a[2]), dtype=float)
            except (EvalError, TypeError, ValueError):
                raise EvalError("windturbine: weibull بردار "
                                "عددی است") from None
            if w.size == 1 and w.ravel()[0] == 0:
                weibull = None
            elif w.size == 2 and min(w.shape) == 1 \
                    and np.all(np.isfinite(w)) and np.all(w > 0):
                weibull = w.ravel()
            else:
                raise EvalError(
                    "windturbine: weibull یعنی [k c] مثبت، یا ۰ "
                    "برای صرف‌نظر")
        rho = 1.225
        if len(a) == 4:
            try:
                rho = float(H["scalar"](a[3]))
            except (EvalError, TypeError, ValueError):
                raise EvalError("windturbine: rho اسکالر است") \
                    from None
            if not math.isfinite(rho) or not 0.5 <= rho <= 1.6:
                raise EvalError("windturbine: چگالی هوا میان ۰٫۵ "
                                "و ۱٫۶ است")
        corr = (rho / 1.225) ** (1.0 / 3.0)

        def power(speed):
            speed = np.asarray(speed, dtype=float)
            veq = speed * corr
            p = np.zeros_like(speed)
            cubic = (veq >= v_ci) & (veq < v_r) & (speed < v_co)
            p[cubic] = p_rated * (veq[cubic] ** 3 - v_ci ** 3) \
                / (v_r ** 3 - v_ci ** 3)
            rated = (veq >= v_r) & (speed < v_co)
            p[rated] = p_rated
            return p

        p = power(v)
        aep = 0.0
        if weibull is not None:
            k_w, c_w = weibull
            grid = np.arange(0.0, 40.0001, 0.01)
            pdf = (k_w / c_w) * (grid / c_w) ** (k_w - 1) \
                * np.exp(-(grid / c_w) ** k_w)
            pdf[0] = 0.0 if k_w > 1 else pdf[1]
            mean_w = float(np.trapz(power(grid) * pdf, grid))
            aep = mean_w * 8760.0 / 1000.0     # MWh per year
            capacity_factor = mean_w / p_rated
        else:
            capacity_factor = float(p.mean() / p_rated)
        row = {
            "meanPower": num(p.mean()),
            "energyKWh": num(p.sum()),
            "aepMWh": num(aep),
            "capacityFactor": num(capacity_factor),
            "cpRated": num(cp_rated),
            "sweptArea": num(area),
            "specificPower": num(p_rated * 1000.0 / area),
        }
        info = StructArray(list(row.keys()), [[row]])
        return multi_out(it, [p.reshape(-1, 1), info])

    return {
        "windturbine": (
            windturbine,
            "[P, info] = windturbine(v, params, weibull, rho)\n"
            "منحنی توان توربین بادی و تولید سالانه: v سرعت‌های "
            "باد m/s و params یعنی [توان نامی kW، سرعت آغاز، سرعت "
            "نامی، سرعت قطع، قطر روتور m] است. زیر سرعت آغاز و از "
            "سرعت قطع به بالا توان صفر، میان نامی و قطع توان نامی "
            "و در میان آن‌ها درون‌یابی مکعبی است؛ چگالی هوا rho "
            "(پیش‌فرض ۱٫۲۲۵) ناحیهٔ مکعبی را با سرعت معادل تصحیح "
            "می‌کند. با weibull یعنی [k c] تولید سالانه aepMWh از "
            "انتگرال منحنی روی چگالی وایبول می‌آید (۰ یعنی "
            "صرف‌نظر). P توان kW هر سرعت (ستونی) و info توان "
            "میانگین سری، انرژی سری ساعتی، ضریب ظرفیت، Cp نامی و "
            "توان ویژه را می‌دهد؛ Cp بالای حد بتز ۰٫۵۹۳ خطاست.\n"
            "مثال: [P, info] = windturbine([0 5 8 12 20], "
            "[2000 3 12 25 90], [2 8])",
            (-1, 2), "انرژی و محیط‌زیست"),
    }
