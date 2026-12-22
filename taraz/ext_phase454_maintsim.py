"""Phase 454: maintenance simulation - failures vs preventive work.

Each machine ages while running.  Time to failure is Weibull with
the given shape and scale (shape 0 means a deterministic lifetime of
exactly scale).  A preventive-maintenance visit is due every
pmInterval units of operating age (Inf disables PM); whichever comes
first, failure or PM, takes the machine down for its fixed duration
and restores it as-good-as-new.  Events at or after the horizon are
not counted; downtime is clipped at the horizon.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, what, allow_inf=False):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"maintsim: {what} باید عددی باشد") \
                from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0:
            raise EvalError(f"maintsim: {what} بردار عددی ناتهی است")
        a = a.ravel()
        if np.any(np.isnan(a)) or (not allow_inf
                                   and not np.all(np.isfinite(a))):
            raise EvalError(f"maintsim: {what} نباید NaN"
                            + ("" if allow_inf else " یا Inf")
                            + " داشته باشد")
        return a

    def sc(v, what, allow_inf=False):
        a = vec(v, what, allow_inf)
        if a.size != 1:
            raise EvalError(f"maintsim: {what} اسکالر است")
        return float(a[0])

    def maintsim(it, a):
        if not 6 <= len(a) <= 9:
            raise EvalError("maintsim شش تا نه ورودی می‌خواهد: "
                            "[perMachine, info] = maintsim(horizon, "
                            "shape, scale, pmInterval, pmDuration, "
                            "repairDuration, seed, nMachines, costs)")
        horizon = sc(a[0], "horizon")
        shape = sc(a[1], "shape")
        scale = sc(a[2], "scale")
        pm_interval = sc(a[3], "pmInterval", allow_inf=True)
        pm_dur = sc(a[4], "pmDuration")
        repair_dur = sc(a[5], "repairDuration")
        seed = sc(a[6], "seed") if len(a) >= 7 else 1.0
        machines = sc(a[7], "nMachines") if len(a) >= 8 else 1.0
        costs = np.zeros(3)
        if len(a) == 9:
            costs = vec(a[8], "costs")
            if len(costs) != 3 or np.any(costs < 0):
                raise EvalError("maintsim: costs بردار [هر PM، هر "
                                "خرابی، هر واحد توقف] نامنفی است")
        if horizon <= 0:
            raise EvalError("maintsim: horizon مثبت است")
        if shape < 0 or scale <= 0:
            raise EvalError("maintsim: shape نامنفی است (صفر یعنی عمر "
                            "قطعی) و scale مثبت")
        if pm_interval <= 0:
            raise EvalError("maintsim: pmInterval مثبت یا Inf است "
                            "(Inf یعنی بدون نگهداری پیشگیرانه)")
        if pm_dur < 0 or repair_dur < 0:
            raise EvalError("maintsim: مدت PM و تعمیر منفی نمی‌شود")
        if seed < 0 or seed != int(seed):
            raise EvalError("maintsim: seed عدد صحیح نامنفی است")
        if machines < 1 or machines != int(machines) \
                or machines > 10000:
            raise EvalError("maintsim: nMachines عدد صحیح میان 1 و "
                            "10000 است")
        machines = int(machines)
        rng = np.random.default_rng(int(seed))

        per = np.zeros((machines, 4))  # failures, PMs, downtime, avail
        for m in range(machines):
            t = 0.0
            failures = 0
            pms = 0
            downtime = 0.0
            while t < horizon:
                ttf = scale if shape == 0 \
                    else float(rng.weibull(shape) * scale)
                t_fail = t + ttf
                t_pm = t + pm_interval
                if t_pm <= t_fail and t_pm < horizon:
                    pms += 1
                    down = min(pm_dur, horizon - t_pm)
                    downtime += down
                    t = t_pm + pm_dur
                elif t_fail < horizon:
                    failures += 1
                    down = min(repair_dur, horizon - t_fail)
                    downtime += down
                    t = t_fail + repair_dur
                else:
                    break
            per[m] = [failures, pms, downtime,
                      1 - downtime / horizon]
        failures = float(np.sum(per[:, 0]))
        pms = float(np.sum(per[:, 1]))
        downtime = float(np.sum(per[:, 2]))
        operating = machines * horizon - downtime
        total_cost = float(costs[0] * pms + costs[1] * failures
                           + costs[2] * downtime)
        fields = ["failures", "pmCount", "downtime", "availability",
                  "totalCost", "costRate", "mtbfObserved",
                  "operatingTime"]
        row = {
            "failures": num(failures),
            "pmCount": num(pms),
            "downtime": num(downtime),
            "availability": num(1 - downtime / (machines * horizon)),
            "totalCost": num(total_cost),
            "costRate": num(total_cost / (machines * horizon)),
            "mtbfObserved": num(operating / failures)
            if failures > 0 else num(np.inf),
            "operatingTime": num(operating),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [per, info])

    return {"maintsim": (
        maintsim,
        "[perMachine, info] = maintsim(horizon, shape, scale, "
        "pmInterval, pmDuration, repairDuration, seed, nMachines, "
        "costs)\n"
        "نگهداری با خرابی و تعمیر: عمر هر ماشین وایبول با شکل shape و "
        "مقیاس scale است (shape صفر یعنی عمر قطعی برابر scale) و "
        "نگهداری پیشگیرانه هر pmInterval واحد سن کاری سررسید می‌شود "
        "(Inf یعنی بدون PM)؛ هرکدام زودتر برسد ماشین را به اندازهٔ "
        "مدت ثابت خودش می‌خواباند و نو می‌کند. رویداد در افق یا پس از "
        "آن شمرده نمی‌شود و توقف در افق بریده می‌شود. perMachine "
        "ستون‌های [خرابی، PM، توقف، دسترس‌پذیری] هر ماشین و info "
        "جمع‌ها، دسترس‌پذیری، هزینهٔ کل با costs = [هر PM، هر خرابی، "
        "هر واحد توقف] و MTBF مشاهده‌شده را می‌دهد.\n"
        "مثال: [per, info] = maintsim(100, 0, 30, 20, 2, 5)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
