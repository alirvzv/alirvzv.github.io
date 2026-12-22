"""Phase 195: aggplan -- aggregate production planning (APP) as an LP:
regular + overtime production, inventory/backlog, workforce with
hiring/firing, solved exactly with HiGHS (scipy.optimize.linprog)."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    OPTS = ["ProdPerWorker", "OvertimeFrac", "Wage", "OvertimeCost",
            "MaterialCost", "HireCost", "FireCost", "HoldingCost",
            "BacklogCost", "InitialWorkers", "InitialInventory",
            "MaxWorkers", "MinWorkers", "FinalInventory"]

    def aggplan(it, a):
        if len(a) < 1:
            raise EvalError("aggplan: aggplan(demand, 'ProdPerWorker',"
                            " p, ...)")
        demand = np.asarray(H["as_array"](a[0]), dtype=float).ravel()
        if demand.size == 0 or not np.isfinite(demand).all() or \
                (demand < 0).any():
            raise EvalError("aggplan: تقاضا بردار متناهیِ نامنفی است")
        T = demand.size
        opts = H["name_value"]("aggplan", list(a[1:]), OPTS)

        def par(name, default):
            if name not in opts:
                return np.full(T, float(default))
            v = np.asarray(H["as_array"](opts[name]), dtype=float)
            if v.size == 1:
                return np.full(T, float(v.ravel()[0]))
            v = v.ravel()
            if v.size != T:
                raise EvalError(
                    f"aggplan: {name} اسکالر یا بردار {T} دوره‌ای است")
            return v

        ppw = par("ProdPerWorker", 1.0)
        otf = par("OvertimeFrac", 0.5)
        wage = par("Wage", 0.0)
        otc = par("OvertimeCost", 0.0)     # per overtime unit
        mat = par("MaterialCost", 0.0)     # per unit produced
        hire_c = par("HireCost", 0.0)
        fire_c = par("FireCost", 0.0)
        hold = par("HoldingCost", 0.0)
        back = par("BacklogCost", 1e6)     # default: meet demand
        for nm, v in (("ProdPerWorker", ppw), ("OvertimeFrac", otf),
                      ("Wage", wage), ("OvertimeCost", otc),
                      ("MaterialCost", mat), ("HireCost", hire_c),
                      ("FireCost", fire_c), ("HoldingCost", hold),
                      ("BacklogCost", back)):
            if not np.isfinite(v).all() or (v < 0).any():
                raise EvalError(f"aggplan: {nm} نامنفی و متناهی است")
        if (ppw <= 0).any():
            raise EvalError("aggplan: ProdPerWorker باید مثبت باشد")

        def scalar_par(name, default):
            if name not in opts:
                return float(default)
            return float(H["scalar"](opts[name]))

        w0 = scalar_par("InitialWorkers", 0.0)
        i0 = scalar_par("InitialInventory", 0.0)
        wmax = scalar_par("MaxWorkers", np.inf)
        wmin = scalar_par("MinWorkers", 0.0)
        ifinal = scalar_par("FinalInventory", 0.0)
        if w0 < 0 or i0 < 0 or wmin < 0 or ifinal < 0 or wmax < wmin:
            raise EvalError("aggplan: نیروی آغازین و موجودی و کران‌ها "
                            "نامنفی و MaxWorkers >= MinWorkers است")

        # variables per period: [R, O, I, B, W, Hire, Fire]
        nv = 7 * T

        def idx(t, k):
            return 7 * t + k

        c = np.zeros(nv)
        for t in range(T):
            c[idx(t, 0)] = mat[t]
            c[idx(t, 1)] = mat[t] + otc[t]
            c[idx(t, 2)] = hold[t]
            c[idx(t, 3)] = back[t]
            c[idx(t, 4)] = wage[t]
            c[idx(t, 5)] = hire_c[t]
            c[idx(t, 6)] = fire_c[t]
        Aeq, beq, Aub, bub = [], [], [], []
        for t in range(T):
            # I_t - B_t - R_t - O_t = (I-B)_{t-1} - demand_t
            row = np.zeros(nv)
            row[idx(t, 2)], row[idx(t, 3)] = 1, -1
            row[idx(t, 0)], row[idx(t, 1)] = -1, -1
            rhs = -demand[t]
            if t == 0:
                rhs += i0
            else:
                row[idx(t - 1, 2)], row[idx(t - 1, 3)] = -1, 1
            Aeq.append(row)
            beq.append(rhs)
            # W_t - Hire_t + Fire_t = W_{t-1}
            row = np.zeros(nv)
            row[idx(t, 4)], row[idx(t, 5)], row[idx(t, 6)] = 1, -1, 1
            if t == 0:
                Aeq.append(row)
                beq.append(w0)
            else:
                row[idx(t - 1, 4)] = -1
                Aeq.append(row)
                beq.append(0.0)
            # R_t - ppw * W_t <= 0 ;  O_t - otf*ppw * W_t <= 0
            row = np.zeros(nv)
            row[idx(t, 0)], row[idx(t, 4)] = 1, -ppw[t]
            Aub.append(row)
            bub.append(0.0)
            row = np.zeros(nv)
            row[idx(t, 1)], row[idx(t, 4)] = 1, -otf[t] * ppw[t]
            Aub.append(row)
            bub.append(0.0)
        if ifinal > 0:
            # net final stock: I_T - B_T >= ifinal (a gross I_T bound
            # could be faked by holding stock and backlog at once)
            row = np.zeros(nv)
            row[idx(T - 1, 2)] = -1
            row[idx(T - 1, 3)] = 1
            Aub.append(row)
            bub.append(-ifinal)
        bounds = []
        for t in range(T):
            bounds += [(0, None)] * 4 + [(wmin, wmax if np.isfinite(wmax)
                                          else None)] + [(0, None)] * 2
        from scipy.optimize import linprog
        res = linprog(c, A_ub=np.array(Aub), b_ub=np.array(bub),
                      A_eq=np.array(Aeq), b_eq=np.array(beq),
                      bounds=bounds, method="highs")
        if not res.success:
            raise EvalError(
                "aggplan: برنامهٔ شدنی یافت نشد (ظرفیت نیروی کار یا "
                f"موجودی پایانی را بنگر): {res.message}")
        x = res.x.reshape(T, 7)
        x[np.abs(x) < 1e-9] = 0.0
        plan = np.column_stack([demand, x])
        # cost breakdown from the solution itself
        parts = {
            "WageCost": float((wage * x[:, 4]).sum()),
            "OvertimeCost": float((otc * x[:, 1]).sum()),
            "MaterialCost": float((mat * (x[:, 0] + x[:, 1])).sum()),
            "HireCost": float((hire_c * x[:, 5]).sum()),
            "FireCost": float((fire_c * x[:, 6]).sum()),
            "HoldingCost": float((hold * x[:, 2]).sum()),
            "BacklogCost": float((back * x[:, 3]).sum()),
        }
        total = float(sum(parts.values()))
        fields = ["TotalCost"] + list(parts) + \
            ["TotalProduction", "PeakWorkers", "EndBacklog"]
        info = H["StructArray"](fields, [[dict(
            {"TotalCost": np.array([[total]]),
             "TotalProduction": np.array(
                 [[float(x[:, 0].sum() + x[:, 1].sum())]]),
             "PeakWorkers": np.array([[float(x[:, 4].max())]]),
             "EndBacklog": np.array([[float(x[-1, 3])]])},
            **{k: np.array([[v]]) for k, v in parts.items()})]])
        return H["multi_out"](it, [plan, np.array([[total]]), info])

    cat = "جعبه‌ابزار مهندسی صنایع"
    return {
        "aggplan": (aggplan,
            "[plan, total, info] = aggplan(demand, 'ProdPerWorker', p, 'Wage', w, ...)\n"
            "برنامه‌ریزی تولید ادغامی با LP دقیق: demand تقاضای هر دوره و تصمیم‌ها تولید عادی و اضافه‌کاری و موجودی و پس‌افت و شمار کارگر و استخدام و اخراج‌اند. گزینه‌ها (اسکالر یا بردار هم‌طول demand): ProdPerWorker تولید عادی هر کارگر در دوره (پیش‌فرض 1)، OvertimeFrac سقف اضافه‌کاری به نسبت ظرفیت عادی (0.5)، Wage دستمزد هر کارگر در دوره، OvertimeCost هزینهٔ هر واحد اضافه‌کاری، MaterialCost هزینهٔ هر واحد تولید، HireCost و FireCost هزینهٔ هر استخدام و اخراج، HoldingCost و BacklogCost هزینهٔ هر واحد موجودی و پس‌افت در دوره (پس‌افت پیش‌فرض بسیار گران است تا تقاضا برآورده شود)، InitialWorkers و InitialInventory و MinWorkers و MaxWorkers و FinalInventory. plan سطر هر دوره [demand regular overtime inventory backlog workers hire fire] و info ریز هزینه‌هاست. کارگر پیوسته است (LP)، نه صحیح.\n"
            "مثال: [plan, total] = aggplan([100 120 90], 'ProdPerWorker', 10, 'InitialWorkers', 10, 'Wage', 50, 'OvertimeCost', 3, 'HireCost', 200, 'FireCost', 100)",
            (-1, 3), cat),
    }
