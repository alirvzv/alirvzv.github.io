"""Phase 567: routings -- operation routing sheet analysis.

Each row is one operation: [centre, runTimePerUnit, setupTime,
queueTime, moveTime, waitTime] in a common time unit.  For a lot
size the sheet gives setup, total run, queue/move/wait and lead time
per operation, standard time per unit with allowance, and -- with
centre rates and available hours -- unit conversion cost, load per
centre, bottleneck and the maximum lot rate each centre supports.
An optional learning rate turns runTimePerUnit into the first-unit
time and sums the exact unit times a*x^b over the lot.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "جعبه‌ابزار مهندسی صنایع"
    OPTS = ["LotSize", "Allowance", "LearningRate", "CentreRate",
            "AvailableHours", "Efficiency"]

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"routings: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"routings: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"routings: {what} ماتریس متناهی ناتهی است")
        return a

    def routings(it, a):
        if len(a) < 1:
            raise EvalError("routings: [sheet, info] = routings(ops, "
                            "'LotSize', q, ...)")
        ops = mat(a[0], "ops (عملیات × [مرکز اجرا راه‌اندازی صف جابه‌جایی انتظار])")
        if ops.shape[1] not in (2, 3, 6):
            raise EvalError("routings: هر سطر ops یا [centre run] یا "
                            "[centre run setup] یا شش‌ستونی "
                            "[centre run setup queue move wait] است")
        full = np.zeros((ops.shape[0], 6))
        full[:, :ops.shape[1]] = ops
        ops = full
        K = ops.shape[0]
        if K > 1000:
            raise EvalError("routings: حداکثر 1000 عملیات")
        centre = ops[:, 0]
        if np.any(centre < 1) or np.any(centre != np.round(centre)):
            raise EvalError("routings: شمارهٔ مرکز عدد صحیح مثبت است")
        if np.any(ops[:, 1:] < 0):
            raise EvalError("routings: زمان‌های عملیات نامنفی‌اند")
        if np.any(ops[:, 1] <= 0):
            raise EvalError("routings: زمان اجرای هر واحد مثبت است")
        C = int(centre.max())
        opts = H["name_value"]("routings", list(a[1:]), OPTS)
        lot = float(H["scalar"](opts["LotSize"])) if "LotSize" in opts else 1.0
        if lot < 1 or lot != int(lot) or lot > 10_000_000:
            raise EvalError("routings: LotSize عدد صحیح میان 1 و 10000000 است")
        lot = int(lot)
        allowance = float(H["scalar"](opts["Allowance"])) \
            if "Allowance" in opts else 0.0
        if not 0 <= allowance < 1:
            raise EvalError("routings: Allowance کسر میان 0 و کمتر از 1 است")
        learn = float(H["scalar"](opts["LearningRate"])) \
            if "LearningRate" in opts else 1.0
        if not 0 < learn <= 1:
            raise EvalError("routings: LearningRate میان 0 و 1 است "
                            "(1 یعنی بی‌یادگیری)")

        def centre_vec(name):
            if name not in opts:
                return None
            v = mat(opts[name], name).ravel()
            if v.size == 1:
                return np.full(C, float(v[0]))
            if v.size != C:
                raise EvalError(f"routings: {name} اسکالر یا بردار "
                                f"{C} مرکزی است")
            return v

        rate = centre_vec("CentreRate")
        avail = centre_vec("AvailableHours")
        eff = centre_vec("Efficiency")
        if eff is None:
            eff = np.ones(C)
        if np.any((eff <= 0) | (eff > 1)):
            raise EvalError("routings: Efficiency میان 0 و 1 است")
        if rate is not None and np.any(rate < 0):
            raise EvalError("routings: CentreRate نامنفی است")
        if avail is not None and np.any(avail < 0):
            raise EvalError("routings: AvailableHours نامنفی است")

        run_unit = ops[:, 1]
        if learn < 1:
            # Exact sum of unit times a*x^b, x = 1..lot, chunked.
            b = np.log2(learn)
            factor = 0.0
            step = 100000
            for lo in range(1, lot + 1, step):
                x = np.arange(lo, min(lot, lo + step - 1) + 1, dtype=float)
                factor += float(np.sum(x ** b))
            run_total = run_unit * factor
            avg_unit = run_total / lot
        else:
            run_total = run_unit * lot
            avg_unit = run_unit.copy()
        setup = ops[:, 2]
        queue, move, wait = ops[:, 3], ops[:, 4], ops[:, 5]
        lead_op = setup + run_total + queue + move + wait
        std_unit = (setup / lot + avg_unit) * (1 + allowance)
        sheet = np.column_stack([centre, setup, run_total, queue, move,
                                 wait, lead_op, std_unit])
        load = np.zeros(C)
        for k in range(K):
            load[int(centre[k]) - 1] += (setup[k] + run_total[k]) / \
                eff[int(centre[k]) - 1]
        bottleneck = int(np.argmax(load)) + 1
        unit_cost = float(np.sum(std_unit * rate[centre.astype(int) - 1])) \
            if rate is not None else 0.0
        capacity_units = np.full(C, np.inf)
        if avail is not None:
            # Units per available period if this centre ran only this
            # routing: solve setup + q*run <= avail*eff per centre
            # aggregated over its operations (setup once per lot).
            for c in range(C):
                rows = centre == c + 1
                if not np.any(rows):
                    continue
                s = float(setup[rows].sum())
                r = float(avg_unit[rows].sum())
                capacity_units[c] = max(avail[c] * eff[c] - s, 0.0) / r \
                    if r > 0 else np.inf
        fields = ["totalLeadTime", "standardTimePerUnit", "centreLoad",
                  "bottleneckCentre", "unitConversionCost",
                  "capacityUnits", "maxUnitsPerPeriod", "lotSize"]
        info = H["StructArray"](fields, [[{
            "totalLeadTime": np.array([[float(lead_op.sum())]]),
            "standardTimePerUnit": np.array([[float(std_unit.sum())]]),
            "centreLoad": load.reshape(1, -1),
            "bottleneckCentre": np.array([[float(bottleneck)]]),
            "unitConversionCost": np.array([[unit_cost]]),
            "capacityUnits": capacity_units.reshape(1, -1),
            "maxUnitsPerPeriod": np.array(
                [[float(np.min(capacity_units))]]),
            "lotSize": np.array([[float(lot)]]),
        }]])
        return H["multi_out"](it, [sheet, info])

    help_text = (
        "[sheet, info] = routings(ops, 'LotSize', q, 'Allowance', a, 'CentreRate', r, 'AvailableHours', h)\n"
        "برگهٔ مسیر عملیات: هر سطر ops یک عملیات است با ستون‌های [centre runTimePerUnit setupTime "
        "queueTime moveTime waitTime] (دو یا سه ستون نخست هم پذیرفته است و بقیه صفر می‌شود) و همهٔ "
        "زمان‌ها هم‌واحدند. sheet برای دسته‌ای به اندازهٔ LotSize سطر هر عملیات "
        "[centre setup runTotal queue move wait leadTime standardTimePerUnit] را می‌دهد؛ زمان "
        "استاندارد هر واحد (راه‌اندازی سرشکن + اجرای متوسط) × (1+Allowance) است. LearningRate کمتر "
        "از 1 زمان اجرا را زمان واحد نخست می‌گیرد و مجموع دقیق زمان واحدها با منحنی یادگیری "
        "a*x^log2(rate) حساب می‌شود. info زمان پیشبرد کل، زمان استاندارد هر واحد، بار هر مرکز "
        "(با Efficiency)، مرکز گلوگاه، هزینهٔ تبدیل هر واحد با CentreRate و ظرفیت واحدی هر مرکز "
        "در دوره با AvailableHours است.\n"
        "مثال: [sheet, info] = routings([1 0.1 30 60 10 20; 2 0.2 15 30 5 10], 'LotSize', 100, 'Allowance', 0.1)")
    return {"routings": (routings, help_text, (-1, 2), CAT)}
