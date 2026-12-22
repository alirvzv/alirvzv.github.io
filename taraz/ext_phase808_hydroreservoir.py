"""Phase 808: hydroreservoir -- optimal reservoir operation (LP).

hydroreservoir(inflow, params, prices): inflow in m3/s per
period, params = [capacityMm3 storage0Mm3 turbineMax minRelease
head_m efficiency dtHours] (dt optional, default 24).  The LP
chooses turbine release, spill and end-of-period storage to
maximise energy value (prices per MWh, default all ones, i.e.
maximise energy) subject to storage bounds, release bounds and
final storage at least the initial storage, so the horizon
cannot be drained for free.  Energy uses E = eta * rho * g * H *
V with rho*g = 9810 N/m3 at constant head.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def hydroreservoir(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "hydroreservoir دو یا سه ورودی می‌خواهد: "
                "[sched, info] = hydroreservoir(inflow, params, "
                "prices)")
        try:
            inflow = np.asarray(H["as_array"](a[0]), dtype=float)
            params = np.asarray(H["as_array"](a[1]), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError("hydroreservoir: ورودی‌ها عددی‌اند") \
                from None
        if inflow.size == 0 or min(inflow.shape) != 1 \
                or not np.all(np.isfinite(inflow)) \
                or np.any(inflow < 0):
            raise EvalError("hydroreservoir: inflow بردار ورودی "
                            "نامنفی m3/s هر دوره است")
        inflow = inflow.ravel()
        horizon = len(inflow)
        if horizon > 8760:
            raise EvalError("hydroreservoir: بیش از ۸۷۶۰ دوره "
                            "پذیرفته نیست")
        if params.size not in (6, 7) or min(params.shape) != 1 \
                or not np.all(np.isfinite(params)):
            raise EvalError(
                "hydroreservoir: params بردار [ظرفیت Mm3، ذخیرهٔ "
                "آغازین Mm3، بیشینهٔ توربین m3/s، کمینهٔ رهاسازی، "
                "هد m، بازده] است و dt ساعت اختیاری هفتم است")
        vals = list(params.ravel()) + [24.0]
        cap, s0, turb_max, rel_min, head, eta, dt = vals[:7]
        if cap <= 0 or not 0 <= s0 <= cap or turb_max <= 0 \
                or not 0 <= rel_min <= turb_max or head <= 0 \
                or not 0 < eta <= 1 or dt <= 0:
            raise EvalError(
                "hydroreservoir: ظرفیت و هد و dt مثبت، ذخیرهٔ "
                "آغازین در [0, ظرفیت]، رهاسازی کمینه در "
                "[0, بیشینهٔ توربین] و بازده در (0,1] است")
        prices = np.ones(horizon)
        if len(a) == 3:
            try:
                prices = np.asarray(H["as_array"](a[2]),
                                    dtype=float)
            except (EvalError, TypeError, ValueError):
                raise EvalError("hydroreservoir: prices بردار "
                                "عددی است") from None
            if prices.size != horizon \
                    or min(prices.shape) != 1 \
                    or not np.all(np.isfinite(prices)):
                raise EvalError(
                    "hydroreservoir: prices قیمت هر دوره به ازای "
                    "MWh و هم‌طول inflow است")
            prices = prices.ravel()
        # MWh per (m3/s over one period): eta*9810*H*dt*3600 J.
        mwh_per_flow = eta * 9810.0 * head * dt * 3600.0 / 3.6e9
        vol = dt * 3600.0 / 1e6        # Mm3 per (m3/s * period)
        t = horizon
        # Variables: release, spill, storage (end of period).
        cvec = np.concatenate([-prices * mwh_per_flow,
                               np.zeros(2 * t)])
        rows = np.zeros((t, 3 * t))
        rhs = np.zeros(t)
        for k in range(t):
            rows[k, 2 * t + k] = 1.0
            if k > 0:
                rows[k, 2 * t + k - 1] = -1.0
            rows[k, k] = vol
            rows[k, t + k] = vol
            rhs[k] = (s0 if k == 0 else 0.0) + inflow[k] * vol
        bounds = ([(rel_min, turb_max)] * t
                  + [(0.0, None)] * t
                  + [(0.0, cap)] * t)
        bounds[-1] = (s0, cap)
        from scipy.optimize import linprog
        res = linprog(cvec, A_eq=rows, b_eq=rhs, bounds=bounds,
                      method="highs")
        if not res.success:
            raise EvalError(
                "hydroreservoir: برنامه شدنی نیست؛ رهاسازی "
                "کمینه یا ذخیرهٔ پایانی با آب موجود دست‌یافتنی "
                "نیست")
        release = res.x[:t]
        spill = np.where(res.x[t:2 * t] < 1e-12, 0.0,
                         res.x[t:2 * t])
        storage = res.x[2 * t:]
        energy = release * mwh_per_flow
        installed = eta * 9810.0 * head * turb_max / 1e6   # MW
        sched = np.column_stack([storage, release, spill, energy])
        row = {
            "totalEnergyMWh": num(energy.sum()),
            "revenue": num(np.sum(prices * energy)),
            "finalStorage": num(storage[-1]),
            "totalSpillMm3": num(spill.sum() * vol),
            "installedMW": num(installed),
            "capacityFactor": num(
                energy.sum() / (installed * dt * t)),
        }
        info = StructArray(list(row.keys()), [[row]])
        return multi_out(it, [sched, info])

    return {
        "hydroreservoir": (
            hydroreservoir,
            "[sched, info] = hydroreservoir(inflow, params, "
            "prices)\n"
            "بهره‌برداری بهینهٔ مخزن برق‌آبی با برنامه‌ریزی خطی: "
            "inflow ورودی m3/s هر دوره و params یعنی [ظرفیت Mm3، "
            "ذخیرهٔ آغازین Mm3، بیشینهٔ دبی توربین m3/s، کمینهٔ "
            "رهاسازی توربین، هد m، بازده] است و عضو هفتم اختیاری "
            "dt ساعت هر دوره (پیش‌فرض ۲۴) است. prices قیمت هر "
            "دوره به ازای MWh است و بی آن انرژی بیشینه می‌شود؛ "
            "ذخیرهٔ پایانی دست‌کم ذخیرهٔ آغازین می‌ماند تا افق "
            "رایگان خالی نشود و انرژی از eta*rho*g*H*V با هد ثابت "
            "می‌آید. sched ستون‌های [ذخیرهٔ پایان دوره Mm3، "
            "رهاسازی، سرریز، انرژی MWh] و info انرژی و درآمد کل، "
            "سرریز کل، توان نصب‌شده و ضریب ظرفیت را می‌دهد.\n"
            "مثال: [sched, info] = hydroreservoir([10 0], "
            "[10 0 100 0 100 0.9 1], [10 100])",
            (-1, 2), "انرژی و محیط‌زیست"),
    }
