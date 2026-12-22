"""Phase 562: aggregateplan -- multi-family aggregate planning (LP).

Extends aggplan (single family) to several product families sharing
one workforce: each family has its own demand, productivity, material
/ overtime / subcontract / holding / backlog costs and subcontract
capacity, while workers, hiring and firing are shared.  Regular
production of family f consumes reg_f / ProdPerWorker_f workers;
overtime labour is capped at OvertimeFrac of the workforce.  Solved
exactly with HiGHS (scipy.optimize.linprog); workers are continuous.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "جعبه‌ابزار مهندسی صنایع"
    OPTS = ["ProdPerWorker", "MaterialCost", "OvertimeCost", "SubCost",
            "SubCap", "HoldingCost", "BacklogCost", "InitialInventory",
            "FinalInventory", "Wage", "HireCost", "FireCost",
            "OvertimeFrac", "InitialWorkers", "MinWorkers", "MaxWorkers"]

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"aggregateplan: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"aggregateplan: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"aggregateplan: {what} ماتریس متناهی ناتهی است")
        return a

    def aggregateplan(it, a):
        if len(a) < 1:
            raise EvalError("aggregateplan: aggregateplan(demand, "
                            "'ProdPerWorker', p, 'Wage', w, ...)")
        demand = mat(a[0], "demand (خانواده × دوره)")
        if np.any(demand < 0):
            raise EvalError("aggregateplan: تقاضا نمی‌تواند منفی باشد")
        F, T = demand.shape
        if F > 50 or T > 120:
            raise EvalError("aggregateplan: حداکثر 50 خانواده و 120 دوره")
        opts = H["name_value"]("aggregateplan", list(a[1:]), OPTS)

        def fam(name, default):
            """Per-family parameter: scalar or length-F vector."""
            if name not in opts:
                return np.full(F, float(default))
            v = mat(opts[name], name).ravel()
            if v.size == 1:
                return np.full(F, float(v[0]))
            if v.size != F:
                raise EvalError(f"aggregateplan: {name} اسکالر یا بردار "
                                f"{F} خانوادگی است")
            return v

        def per(name, default):
            """Per-period parameter: scalar or length-T vector."""
            if name not in opts:
                return np.full(T, float(default))
            v = mat(opts[name], name).ravel()
            if v.size == 1:
                return np.full(T, float(v[0]))
            if v.size != T:
                raise EvalError(f"aggregateplan: {name} اسکالر یا بردار "
                                f"{T} دوره‌ای است")
            return v

        ppw = fam("ProdPerWorker", 1.0)
        mat_c = fam("MaterialCost", 0.0)
        ot_c = fam("OvertimeCost", 0.0)
        sub_c = fam("SubCost", 0.0)
        sub_cap = fam("SubCap", 0.0)
        hold_c = fam("HoldingCost", 0.0)
        back_c = fam("BacklogCost", 1e6)
        inv0 = fam("InitialInventory", 0.0)
        invf = fam("FinalInventory", 0.0)
        wage = per("Wage", 0.0)
        hire_c = per("HireCost", 0.0)
        fire_c = per("FireCost", 0.0)
        for nm, v in (("ProdPerWorker", ppw), ("MaterialCost", mat_c),
                      ("OvertimeCost", ot_c), ("SubCost", sub_c),
                      ("SubCap", sub_cap), ("HoldingCost", hold_c),
                      ("BacklogCost", back_c), ("InitialInventory", inv0),
                      ("FinalInventory", invf), ("Wage", wage),
                      ("HireCost", hire_c), ("FireCost", fire_c)):
            if np.any(v < 0):
                raise EvalError(f"aggregateplan: {nm} نامنفی است")
        if np.any(ppw <= 0):
            raise EvalError("aggregateplan: ProdPerWorker باید مثبت باشد")
        if np.any(sub_cap > 0) and "SubCost" not in opts:
            raise EvalError("aggregateplan: با SubCap مثبت، SubCost هم لازم است")

        def scalar_par(name, default):
            return float(H["scalar"](opts[name])) if name in opts \
                else float(default)

        otf = scalar_par("OvertimeFrac", 0.5)
        w0 = scalar_par("InitialWorkers", 0.0)
        wmin = scalar_par("MinWorkers", 0.0)
        wmax = scalar_par("MaxWorkers", np.inf)
        if otf < 0 or w0 < 0 or wmin < 0 or wmax < wmin:
            raise EvalError("aggregateplan: OvertimeFrac و نیروی کار و "
                            "کران‌ها نامنفی و MaxWorkers >= MinWorkers است")

        # Variables: per family-period [reg, ot, sub, inv, back],
        # then per period [workers, hire, fire].
        NF = 5 * F * T
        nv = NF + 3 * T

        def fi(f, t, k):
            return (f * T + t) * 5 + k

        def wi(t, k):
            return NF + 3 * t + k

        c = np.zeros(nv)
        for f in range(F):
            for t in range(T):
                c[fi(f, t, 0)] = mat_c[f]
                c[fi(f, t, 1)] = mat_c[f] + ot_c[f]
                c[fi(f, t, 2)] = sub_c[f]
                c[fi(f, t, 3)] = hold_c[f]
                c[fi(f, t, 4)] = back_c[f]
        for t in range(T):
            c[wi(t, 0)], c[wi(t, 1)], c[wi(t, 2)] = \
                wage[t], hire_c[t], fire_c[t]

        Aeq, beq, Aub, bub = [], [], [], []
        for f in range(F):
            for t in range(T):
                row = np.zeros(nv)
                row[fi(f, t, 3)], row[fi(f, t, 4)] = 1, -1
                row[fi(f, t, 0)] = row[fi(f, t, 1)] = row[fi(f, t, 2)] = -1
                rhs = -demand[f, t]
                if t == 0:
                    rhs += inv0[f]
                else:
                    row[fi(f, t - 1, 3)], row[fi(f, t - 1, 4)] = -1, 1
                Aeq.append(row)
                beq.append(rhs)
            if invf[f] > 0:
                row = np.zeros(nv)
                row[fi(f, T - 1, 3)], row[fi(f, T - 1, 4)] = -1, 1
                Aub.append(row)
                bub.append(-invf[f])
        for t in range(T):
            row = np.zeros(nv)
            row[wi(t, 0)], row[wi(t, 1)], row[wi(t, 2)] = 1, -1, 1
            if t == 0:
                Aeq.append(row)
                beq.append(w0)
            else:
                row[wi(t - 1, 0)] = -1
                Aeq.append(row)
                beq.append(0.0)
            # Shared labour: sum reg_f/ppw_f <= W ; sum ot_f/ppw_f <= otf*W
            row = np.zeros(nv)
            for f in range(F):
                row[fi(f, t, 0)] = 1.0 / ppw[f]
            row[wi(t, 0)] = -1.0
            Aub.append(row)
            bub.append(0.0)
            row = np.zeros(nv)
            for f in range(F):
                row[fi(f, t, 1)] = 1.0 / ppw[f]
            row[wi(t, 0)] = -otf
            Aub.append(row)
            bub.append(0.0)

        bounds = []
        for f in range(F):
            for t in range(T):
                bounds += [(0, None), (0, None), (0, sub_cap[f]),
                           (0, None), (0, None)]
        for t in range(T):
            bounds += [(wmin, wmax if np.isfinite(wmax) else None),
                       (0, None), (0, None)]
        from scipy.optimize import linprog
        res = linprog(c, A_ub=np.array(Aub), b_ub=np.array(bub),
                      A_eq=np.array(Aeq), b_eq=np.array(beq),
                      bounds=bounds, method="highs")
        if not res.success:
            raise EvalError("aggregateplan: برنامهٔ شدنی یافت نشد "
                            f"(ظرفیت یا موجودی پایانی را بنگر): {res.message}")
        x = res.x
        x[np.abs(x) < 1e-9] = 0.0
        blk = x[:NF].reshape(F, T, 5)
        reg, ot, sub = blk[:, :, 0], blk[:, :, 1], blk[:, :, 2]
        inv, back = blk[:, :, 3], blk[:, :, 4]
        workers = x[NF:].reshape(T, 3)
        parts = {
            "WageCost": float(np.dot(wage, workers[:, 0])),
            "HireCost": float(np.dot(hire_c, workers[:, 1])),
            "FireCost": float(np.dot(fire_c, workers[:, 2])),
            "MaterialCost": float(np.sum(mat_c[:, None] * (reg + ot))),
            "OvertimeCost": float(np.sum(ot_c[:, None] * ot)),
            "SubcontractCost": float(np.sum(sub_c[:, None] * sub)),
            "HoldingCost": float(np.sum(hold_c[:, None] * inv)),
            "BacklogCost": float(np.sum(back_c[:, None] * back)),
        }
        total = float(sum(parts.values()))
        fields = ["regular", "overtime", "subcontract", "inventory",
                  "backlog", "workers", "hire", "fire", "TotalCost"] + \
            list(parts) + ["PeakWorkers", "EndBacklog"]
        row = {"regular": reg, "overtime": ot, "subcontract": sub,
               "inventory": inv, "backlog": back,
               "workers": workers[:, 0].reshape(1, -1),
               "hire": workers[:, 1].reshape(1, -1),
               "fire": workers[:, 2].reshape(1, -1),
               "TotalCost": np.array([[total]]),
               "PeakWorkers": np.array([[float(workers[:, 0].max())]]),
               "EndBacklog": np.array([[float(back[:, -1].sum())]])}
        row.update({k: np.array([[v]]) for k, v in parts.items()})
        info = H["StructArray"](fields, [[row]])
        production = reg + ot + sub
        return H["multi_out"](it, [production, np.array([[total]]), info])

    help_text = (
        "[production, total, info] = aggregateplan(demand, 'ProdPerWorker', p, 'Wage', w, ...)\n"
        "برنامه‌ریزی تجمیعی چندخانواده‌ای با LP دقیق: demand ماتریس خانواده×دوره است و خانواده‌ها "
        "نیروی کار مشترک دارند؛ تولید عادی خانوادهٔ f به اندازهٔ reg/ProdPerWorker کارگر می‌خواهد و "
        "کار اضافه‌کاری سقف OvertimeFrac برابر نیروی کار است. گزینه‌های هر خانواده (اسکالر یا بردار "
        "هم‌طول شمار خانواده): ProdPerWorker و MaterialCost و OvertimeCost و SubCost و SubCap و "
        "HoldingCost و BacklogCost (پیش‌فرض بسیار گران؛ OvertimeCost حق‌بیمهٔ هر واحد اضافه‌کاری است و پیش‌فرضش صفر است، پس اگر اضافه‌کاری گران‌تر است باید داده شود) و InitialInventory و FinalInventory؛ "
        "گزینه‌های هر دوره: Wage و HireCost و FireCost؛ و InitialWorkers و MinWorkers و MaxWorkers. "
        "production مجموع تولید هر خانواده در هر دوره و info ریز عادی/اضافه‌کاری/پیمانکاری/موجودی/"
        "پس‌افت و نیروی کار و هزینه‌هاست. کارگر پیوسته است (LP)، نه صحیح.\n"
        "مثال: [prod, total, info] = aggregateplan([100 120 90; 50 60 70], 'ProdPerWorker', [10 5], 'InitialWorkers', 20, 'Wage', 50, 'HireCost', 200, 'FireCost', 100)")
    return {"aggregateplan": (aggregateplan, help_text, (-1, 3), CAT)}
