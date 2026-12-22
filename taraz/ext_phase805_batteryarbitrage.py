"""Phase 805: batteryarbitrage -- optimal battery arbitrage (LP).

Given a price series (per MWh) and battery parameters
[capacityMWh powerMW effCharge effDischarge soc0Frac], the linear
program maximises arbitrage profit minus an optional degradation
cost per MWh of throughput, with charge/discharge efficiencies,
SOC dynamics and a final SOC target (default: back to soc0).
A negligible 1e-9 throughput penalty breaks the degenerate
simultaneous charge/discharge tie at unit efficiency.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def batteryarbitrage(it, a):
        if not 2 <= len(a) <= 5:
            raise EvalError(
                "batteryarbitrage دو تا پنج ورودی می‌خواهد: "
                "[sched, info] = batteryarbitrage(prices, params, "
                "degradation, dt, socFinalFrac)")
        try:
            prices = np.asarray(H["as_array"](a[0]), dtype=float)
            params = np.asarray(H["as_array"](a[1]), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError("batteryarbitrage: ورودی‌ها عددی‌اند") \
                from None
        if prices.size == 0 or min(prices.shape) != 1 \
                or not np.all(np.isfinite(prices)):
            raise EvalError("batteryarbitrage: prices بردار قیمت "
                            "هر دوره (به ازای MWh) است")
        prices = prices.ravel()
        horizon = len(prices)
        if horizon > 8760:
            raise EvalError("batteryarbitrage: بیش از ۸۷۶۰ دوره "
                            "پذیرفته نیست")
        if params.size != 5 or min(params.shape) != 1 \
                or not np.all(np.isfinite(params)):
            raise EvalError(
                "batteryarbitrage: params بردار پنج‌عضوی "
                "[ظرفیتMWh توانMW بازده‌شارژ بازده‌دشارژ "
                "socآغازین] است")
        cap, power, eff_c, eff_d, soc0_frac = params.ravel()
        if cap <= 0 or power <= 0 or not 0 < eff_c <= 1 \
                or not 0 < eff_d <= 1 \
                or not 0 <= soc0_frac <= 1:
            raise EvalError(
                "batteryarbitrage: ظرفیت و توان مثبت، بازده‌ها "
                "در (0,1] و soc آغازین کسر [0,1] است")
        degradation, dt, soc_final_frac = 0.0, 1.0, soc0_frac
        opts = [degradation, dt, soc_final_frac]
        names = ["degradation", "dt", "socFinalFrac"]
        for k, v in enumerate(a[2:]):
            try:
                opts[k] = float(H["scalar"](v))
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    f"batteryarbitrage: {names[k]} اسکالر است") \
                    from None
        degradation, dt, soc_final_frac = opts
        if not math.isfinite(degradation) or degradation < 0 \
                or not math.isfinite(dt) or dt <= 0 \
                or not 0 <= soc_final_frac <= 1:
            raise EvalError(
                "batteryarbitrage: degradation نامنفی، dt مثبت "
                "(ساعت) و soc پایانی کسر [0,1] است")
        # Variables: charge, discharge, soc (end of period).
        t = horizon
        cvec = np.concatenate([
            prices * dt + degradation * dt + 1e-9,
            -prices * dt + degradation * dt + 1e-9,
            np.zeros(t)])
        soc0 = soc0_frac * cap
        rows = np.zeros((t, 3 * t))
        rhs = np.zeros(t)
        for k in range(t):
            rows[k, 2 * t + k] = 1.0
            if k > 0:
                rows[k, 2 * t + k - 1] = -1.0
            rows[k, k] = -eff_c * dt
            rows[k, t + k] = dt / eff_d
            rhs[k] = soc0 if k == 0 else 0.0
        bounds = ([(0.0, power)] * (2 * t)
                  + [(0.0, cap)] * t)
        bounds[-1] = (soc_final_frac * cap, soc_final_frac * cap)
        from scipy.optimize import linprog
        res = linprog(cvec, A_eq=rows, b_eq=rhs, bounds=bounds,
                      method="highs")
        if not res.success:
            raise EvalError(
                "batteryarbitrage: برنامه شدنی نیست؛ soc پایانی "
                "با توان و افق زمانی دست‌یافتنی نیست")
        ch, dis, soc = res.x[:t], res.x[t:2 * t], res.x[2 * t:]
        ch = np.where(ch < 1e-9, 0.0, ch)
        dis = np.where(dis < 1e-9, 0.0, dis)
        revenue = float(np.sum(prices * dis) * dt)
        charge_cost = float(np.sum(prices * ch) * dt)
        throughput = float(np.sum(ch + dis) * dt)
        profit = revenue - charge_cost - degradation * throughput
        sched = np.column_stack([ch, dis, soc])
        row = {
            "profit": num(profit),
            "revenue": num(revenue),
            "chargingCost": num(charge_cost),
            "degradationCost": num(degradation * throughput),
            "throughputMWh": num(throughput),
            "equivalentCycles": num(np.sum(dis) * dt / cap),
            "finalSoc": num(soc[-1]),
        }
        info = StructArray(list(row.keys()), [[row]])
        return multi_out(it, [sched, info])

    return {
        "batteryarbitrage": (
            batteryarbitrage,
            "[sched, info] = batteryarbitrage(prices, params, "
            "degradation, dt, socFinalFrac)\n"
            "آربیتراژ بهینهٔ ذخیره‌ساز باتری با برنامه‌ریزی خطی: "
            "prices قیمت هر دوره به ازای MWh و params یعنی "
            "[ظرفیت MWh، توان MW، بازده شارژ، بازده دشارژ، کسر "
            "soc آغازین] است. degradation هزینهٔ فرسایش به ازای "
            "MWh رفت‌وبرگشت (پیش‌فرض صفر)، dt طول دوره به ساعت "
            "(پیش‌فرض ۱) و socFinalFrac کسر soc پایانی است "
            "(پیش‌فرض بازگشت به soc آغازین). sched ستون‌های "
            "[شارژ MW، دشارژ MW، soc MWh پایان دوره] و info سود "
            "خالص، درآمد، هزینهٔ شارژ و فرسایش، رفت‌وبرگشت کل و "
            "چرخه‌های معادل را می‌دهد.\n"
            "مثال: [sched, info] = batteryarbitrage([10 50], "
            "[10 10 1 1 0])",
            (-1, 2), "انرژی و محیط‌زیست"),
    }
