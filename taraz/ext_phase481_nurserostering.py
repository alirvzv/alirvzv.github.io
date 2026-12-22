"""Phase 481: nurse rostering (nurserostering).

nurserostering(demand, pref, maxConsec, maxShifts): demand(d,s) is
the number of nurses required on day d in shift s (shifts ordered
morning..night); pref(n,d) is the cost of nurse n working day d at
all (Inf = unavailable that day).  Hard rules: demand met exactly,
at most one shift per nurse per day, no night shift followed by a
morning shift next day, at most maxConsec consecutive working days,
at most maxShifts shifts per nurse over the horizon.  Minimises the
total preference cost, exactly, as a binary program (HiGHS via
scipy.optimize.milp).  The returned roster is re-verified rule by
rule; infeasibility is reported, not hidden.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what, allow_inf=False):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"nurserostering: {what} باید عددی باشد") \
                from None
        if a.ndim != 2 or a.size == 0 or np.any(np.isnan(a)) \
                or (not allow_inf and not np.all(np.isfinite(a))):
            raise EvalError(f"nurserostering: {what} ماتریس عددی "
                            "ناتهی است")
        return a

    def nurserostering(it, a):
        if not 2 <= len(a) <= 4:
            raise EvalError("nurserostering دو تا چهار ورودی می‌خواهد: "
                            "[roster, info] = nurserostering(demand, "
                            "pref, maxConsec, maxShifts)")
        demand = mat(a[0], "demand")
        pref = mat(a[1], "pref", allow_inf=True)
        D, S = demand.shape
        N = pref.shape[0]
        if pref.shape[1] != D:
            raise EvalError("nurserostering: pref اندازهٔ پرستار×روز "
                            "است و روزها با demand یکی‌اند")
        if np.any(demand < 0) or np.any(demand != np.round(demand)):
            raise EvalError("nurserostering: تقاضا عدد صحیح نامنفی است")
        if np.any(pref < 0):
            raise EvalError("nurserostering: هزینهٔ ترجیح نامنفی است؛ "
                            "Inf یعنی عدم دسترسی")
        max_consec = D
        max_shifts = D
        for idx, name in ((2, "maxConsec"), (3, "maxShifts")):
            if len(a) > idx:
                v = mat(a[idx], name)
                if v.size != 1 or v.ravel()[0] < 1 \
                        or v.ravel()[0] != int(v.ravel()[0]):
                    raise EvalError(f"nurserostering: {name} عدد صحیح "
                                    "مثبت است")
                if idx == 2:
                    max_consec = int(v.ravel()[0])
                else:
                    max_shifts = int(v.ravel()[0])
        if N * D * S > 6000:
            raise EvalError("nurserostering: حداکثر 6000 متغیر "
                            "پشتیبانی می‌شود")

        def idx(n, d, s):
            return (n * D + d) * S + s

        nvar = N * D * S
        rows, cols, vals, lb, ub = [], [], [], [], []

        def add(terms, lo, hi):
            r = len(lb)
            for c, v in terms:
                rows.append(r)
                cols.append(c)
                vals.append(v)
            lb.append(lo)
            ub.append(hi)

        for d in range(D):  # demand exactly
            for s in range(S):
                add([(idx(n, d, s), 1.0) for n in range(N)],
                    demand[d, s], demand[d, s])
        for n in range(N):
            for d in range(D):  # at most one shift a day
                add([(idx(n, d, s), 1.0) for s in range(S)], 0, 1)
            if S >= 2:  # night -> morning forbidden
                for d in range(D - 1):
                    add([(idx(n, d, S - 1), 1.0),
                         (idx(n, d + 1, 0), 1.0)], 0, 1)
            if max_consec < D:  # consecutive working days
                for d0 in range(D - max_consec):
                    add([(idx(n, d, s), 1.0)
                         for d in range(d0, d0 + max_consec + 1)
                         for s in range(S)], 0, max_consec)
            if max_shifts < D:
                add([(idx(n, d, s), 1.0) for d in range(D)
                     for s in range(S)], 0, max_shifts)

        from scipy.optimize import milp, LinearConstraint, Bounds
        from scipy import sparse
        A = sparse.coo_matrix((vals, (rows, cols)),
                              shape=(len(lb), nvar)).tocsc()
        c = np.zeros(nvar)
        upper = np.ones(nvar)
        for n in range(N):
            for d in range(D):
                for s in range(S):
                    if np.isinf(pref[n, d]):
                        upper[idx(n, d, s)] = 0.0
                    else:
                        c[idx(n, d, s)] = pref[n, d]
        res = milp(c, integrality=np.ones(nvar),
                   bounds=Bounds(np.zeros(nvar), upper),
                   constraints=LinearConstraint(
                       A, np.array(lb, dtype=float),
                       np.array(ub, dtype=float)),
                   options={"time_limit": 60, "mip_rel_gap": 0.0})
        feasible = res.x is not None
        roster = np.zeros((N, D))
        if feasible:
            x = np.round(res.x)
            for n in range(N):
                for d in range(D):
                    for s in range(S):
                        if x[idx(n, d, s)] > 0.5:
                            roster[n, d] = s + 1
            cost = float(sum(pref[n, d] for n in range(N)
                             for d in range(D) if roster[n, d] > 0))
        else:
            cost = float("inf")
        # Independent re-verification of every hard rule.
        violations = 0
        if feasible:
            for d in range(D):
                for s in range(S):
                    if np.sum(roster[:, d] == s + 1) != demand[d, s]:
                        violations += 1
            for n in range(N):
                if np.any((roster[n] > 0)
                          & np.isinf(pref[n])):
                    violations += 1
                if S >= 2:
                    for d in range(D - 1):
                        if roster[n, d] == S and roster[n, d + 1] == 1:
                            violations += 1
                run = 0
                for d in range(D):
                    run = run + 1 if roster[n, d] > 0 else 0
                    if run > max_consec:
                        violations += 1
                if np.sum(roster[n] > 0) > max_shifts:
                    violations += 1
        loads = np.sum(roster > 0, axis=1).astype(float)
        fields = ["cost", "loads", "feasible", "optimal",
                  "violations"]
        row = {
            "cost": num(cost),
            "loads": loads.reshape(1, -1),
            "feasible": H["logical_scalar"](bool(feasible)),
            "optimal": H["logical_scalar"](
                bool(feasible and res.status == 0)),
            "violations": num(violations),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [roster, info])

    return {"nurserostering": (
        nurserostering,
        "[roster, info] = nurserostering(demand, pref, maxConsec, "
        "maxShifts)\n"
        "جدول پرستاران: demand(d,s) شمار پرستار لازم روز d در شیفت s "
        "است (شیفت‌ها از صبح تا شب) و pref(n,d) هزینهٔ کار پرستار n در "
        "روز d (Inf یعنی در دسترس نیست). قاعده‌های سخت: تقاضا دقیق، "
        "حداکثر یک شیفت در روز، ممنوعیت شیفت شب و صبح روز بعد، حداکثر "
        "maxConsec روز پیاپی و حداکثر maxShifts شیفت برای هر پرستار؛ "
        "هزینهٔ کل ترجیح کمینه می‌شود. roster(n,d) صفر یعنی تعطیل و "
        "عدد دیگر شمارهٔ شیفت است؛ info هزینه، بار هر پرستار و "
        "پرچم‌های شدنی و بهینگی را می‌دهد.\n"
        "مثال: [roster, info] = nurserostering([1 1; 1 1; 1 1], "
        "[0 1 0; 1 0 1; 0 0 1], 2)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
