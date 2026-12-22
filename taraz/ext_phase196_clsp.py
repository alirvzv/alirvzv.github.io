"""Phase 196: clsp -- capacitated lot sizing (CLSP) as a MILP solved
exactly with HiGHS (scipy.optimize.milp): setup binaries, setup and
unit processing times against per-period capacity, holding cost,
optional backlog and initial inventory."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    OPTS = ["SetupTime", "UnitTime", "InitialInventory", "BacklogCost",
            "ProductionCost", "TimeLimit"]

    def _mat(name, v, what):
        M = np.asarray(H["as_array"](v), dtype=float)
        if M.ndim == 1:
            M = M.reshape(1, -1)
        if M.ndim != 2 or M.size == 0 or not np.isfinite(M).all():
            raise EvalError(f"{name}: {what} ماتریس متناهیِ ناتهی است")
        return M

    def clsp(it, a):
        if len(a) < 4:
            raise EvalError(
                "clsp: clsp(demand, setupCost, holdingCost, capacity)")
        demand = _mat("clsp", a[0], "تقاضا")
        if (demand < 0).any():
            raise EvalError("clsp: تقاضا نامنفی است")
        I, T = demand.shape
        opts = H["name_value"]("clsp", list(a[4:]), OPTS)

        def per_item(name, v, default=None):
            if v is None:
                return np.full(I, float(default))
            x = np.asarray(H["as_array"](v), dtype=float)
            if x.size == 1:
                return np.full(I, float(x.ravel()[0]))
            if x.size == I:
                return x.ravel().astype(float)
            if x.shape == (I, T):
                return x
            raise EvalError(
                f"clsp: {name} اسکالر یا بردار {I} قلمی یا ماتریس "
                f"{I}x{T} است")

        setup_c = per_item("setupCost", a[1])
        hold_c = per_item("holdingCost", a[2])
        cap = np.asarray(H["as_array"](a[3]), dtype=float).ravel()
        if cap.size == 1:
            cap = np.full(T, float(cap[0]))
        if cap.size != T:
            raise EvalError(f"clsp: capacity اسکالر یا بردار {T} "
                            "دوره‌ای است")
        setup_t = per_item("SetupTime", opts.get("SetupTime"), 0.0)
        unit_t = per_item("UnitTime", opts.get("UnitTime"), 1.0)
        init_inv = per_item("InitialInventory",
                            opts.get("InitialInventory"), 0.0)
        if init_inv.ndim == 2:
            raise EvalError("clsp: InitialInventory بردار قلم‌هاست")
        prod_c = per_item("ProductionCost",
                          opts.get("ProductionCost"), 0.0)
        backlog_c = None
        if "BacklogCost" in opts:
            backlog_c = per_item("BacklogCost", opts["BacklogCost"])
            if backlog_c.ndim == 2:
                raise EvalError("clsp: BacklogCost بردار قلم‌هاست")
        for nm, v in (("setupCost", setup_c), ("holdingCost", hold_c),
                      ("capacity", cap), ("SetupTime", setup_t),
                      ("UnitTime", unit_t),
                      ("InitialInventory", init_inv),
                      ("ProductionCost", prod_c)):
            if not np.isfinite(v).all() or (v < 0).any():
                raise EvalError(f"clsp: {nm} نامنفی و متناهی است")
        if backlog_c is not None and (backlog_c < 0).any():
            raise EvalError("clsp: BacklogCost نامنفی است")

        def at(v, i, t):
            return v[i, t] if v.ndim == 2 else v[i]

        # variables: x (IxT), inv (IxT), y binary (IxT), [backlog IxT]
        ncell = I * T
        nb = ncell if backlog_c is not None else 0
        nv = 3 * ncell + nb

        def xi(i, t):
            return i * T + t

        def ii(i, t):
            return ncell + i * T + t

        def yi(i, t):
            return 2 * ncell + i * T + t

        def bi(i, t):
            return 3 * ncell + i * T + t

        c = np.zeros(nv)
        for i in range(I):
            for t in range(T):
                c[xi(i, t)] = at(prod_c, i, t)
                c[ii(i, t)] = at(hold_c, i, t)
                c[yi(i, t)] = at(setup_c, i, t)
                if backlog_c is not None:
                    c[bi(i, t)] = backlog_c[i]
        rows, lo, hi = [], [], []
        # inventory balance: inv_t - inv_{t-1} - x_t (+backlog terms)
        # = init - demand_0 / -demand_t ; backlog: inv - back net
        for i in range(I):
            for t in range(T):
                row = np.zeros(nv)
                row[ii(i, t)] = 1
                row[xi(i, t)] = -1
                if backlog_c is not None:
                    row[bi(i, t)] = -1
                rhs = -demand[i, t]
                if t == 0:
                    rhs += init_inv[i]
                else:
                    row[ii(i, t - 1)] = -1
                    if backlog_c is not None:
                        row[bi(i, t - 1)] = 1
                rows.append(row)
                lo.append(rhs)
                hi.append(rhs)
        # capacity: sum_i unit_t x_it + setup_t y_it <= cap_t
        for t in range(T):
            row = np.zeros(nv)
            for i in range(I):
                row[xi(i, t)] = at(unit_t, i, t)
                row[yi(i, t)] = at(setup_t, i, t)
            rows.append(row)
            lo.append(-np.inf)
            hi.append(cap[t])
        # linking x_it <= M_it y_it, M = remaining demand (tight)
        for i in range(I):
            for t in range(T):
                row = np.zeros(nv)
                row[xi(i, t)] = 1
                remaining = demand[i, t:].sum()
                if backlog_c is not None:
                    remaining += demand[i, :t].sum()
                cap_m = remaining
                ut = at(unit_t, i, t)
                if ut > 0:
                    cap_m = min(cap_m, cap[t] / ut)
                row[yi(i, t)] = -max(cap_m, 0.0)
                rows.append(row)
                lo.append(-np.inf)
                hi.append(0.0)
        integrality = np.zeros(nv)
        integrality[2 * ncell:3 * ncell] = 1
        from scipy.optimize import milp, LinearConstraint, Bounds
        options = {}
        if "TimeLimit" in opts:
            tl = H["scalar"](opts["TimeLimit"])
            if tl <= 0:
                raise EvalError("clsp: TimeLimit مثبت است")
            options["time_limit"] = float(tl)
        ub = np.full(nv, np.inf)
        if backlog_c is not None:
            for i in range(I):
                ub[bi(i, T - 1)] = 0.0    # backlog cleared by horizon
        res = milp(c, constraints=LinearConstraint(
                       np.array(rows), np.array(lo), np.array(hi)),
                   integrality=integrality,
                   bounds=Bounds(np.zeros(nv), ub),
                   options=options or None)
        if res.x is None or not res.success:
            raise EvalError(
                "clsp: جواب شدنی یافت نشد؛ ظرفیت یا زمان راه‌اندازی "
                f"تقاضا را پوشش نمی‌دهد ({res.message})")
        x = res.x[:ncell].reshape(I, T)
        inv = res.x[ncell:2 * ncell].reshape(I, T)
        y = res.x[2 * ncell:3 * ncell].reshape(I, T)
        for M in (x, inv, y):
            M[np.abs(M) < 1e-7] = 0.0
        y = (y > 0.5).astype(float)
        setup_total = float(sum(at(setup_c, i, t) * y[i, t]
                                for i in range(I) for t in range(T)))
        hold_total = float(sum(at(hold_c, i, t) * inv[i, t]
                               for i in range(I) for t in range(T)))
        prod_total = float(sum(at(prod_c, i, t) * x[i, t]
                               for i in range(I) for t in range(T)))
        back_total = 0.0
        backlog = np.zeros((I, T))
        if backlog_c is not None:
            backlog = res.x[3 * ncell:].reshape(I, T)
            backlog[np.abs(backlog) < 1e-7] = 0.0
            back_total = float((backlog_c[:, None] * backlog).sum())
        total = setup_total + hold_total + prod_total + back_total
        info = H["StructArray"](
            ["SetupCost", "HoldingCost", "ProductionCost",
             "BacklogCost", "Inventory", "Backlog", "NumSetups",
             "CapacityUse"],
            [[{"SetupCost": np.array([[setup_total]]),
               "HoldingCost": np.array([[hold_total]]),
               "ProductionCost": np.array([[prod_total]]),
               "BacklogCost": np.array([[back_total]]),
               "Inventory": inv,
               "Backlog": backlog,
               "NumSetups": np.array([[float(y.sum())]]),
               "CapacityUse": np.array([[
                   sum(at(unit_t, i, t) * x[i, t] +
                       at(setup_t, i, t) * y[i, t] for i in range(I))
                   for t in range(T)]])}]])
        return H["multi_out"](it, [x, y, np.array([[total]]), info])

    cat = "جعبه‌ابزار مهندسی صنایع"
    return {
        "clsp": (clsp,
            "[X, Y, total, info] = clsp(demand, setupCost, holdingCost, capacity, 'SetupTime', st, 'UnitTime', ut)\n"
            "اندازهٔ دستهٔ ظرفیت‌دار چندقلمی با MILP دقیق: demand ماتریس قلم×دوره، setupCost و holdingCost اسکالر یا بردار قلم‌ها (یا ماتریس قلم×دوره)، capacity ظرفیت زمانی هر دوره. گزینه‌ها: SetupTime زمان راه‌اندازی هر قلم، UnitTime زمان تولید هر واحد (پیش‌فرض 1)، InitialInventory موجودی آغازین قلم‌ها، ProductionCost هزینهٔ هر واحد، BacklogCost هزینهٔ پس‌افت هر واحد در دوره (بدون آن تقاضا حتماً سر وقت برآورده می‌شود و با آن پس‌افت تا پایان افق تسویه می‌شود) و TimeLimit. X تولید و Y راه‌اندازی (0/1) هر قلم در هر دوره و info ریز هزینه و موجودی و مصرف ظرفیت است. ناشدنی خطاست.\n"
            "مثال: [X, Y, total] = clsp([10 10 10], 100, 1, 100)",
            (-1, 4), cat),
    }
