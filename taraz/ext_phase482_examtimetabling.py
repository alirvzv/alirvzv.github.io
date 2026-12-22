"""Phase 482: exam timetabling (examtimetabling).

examtimetabling(conflict, nPeriods, size, capacity): conflict(i,j)
is the number of students taking both exams i and j.  Hard rules:
conflicting exams (conflict > 0) never share a period, and the total
size (students) in a period never exceeds capacity.  Objective is
the Carter proximity cost: a conflicting pair placed dist periods
apart pays conflict(i,j) / 2^(dist-1), so students' exams are spread
as far apart as possible.  Solved exactly as a binary program with
pair-period linearisation variables (HiGHS via scipy.optimize.milp);
infeasibility is reported in info.feasible.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def examtimetabling(it, a):
        if not 2 <= len(a) <= 4:
            raise EvalError("examtimetabling دو تا چهار ورودی می‌خواهد: "
                            "[assign, info] = examtimetabling("
                            "conflict, nPeriods, size, capacity)")
        try:
            C = np.asarray(H["as_array"](a[0]), dtype=float)
            Pv = np.asarray(H["as_array"](a[1]), dtype=float)
        except Exception:
            raise EvalError("examtimetabling: ورودی‌ها باید عددی "
                            "باشند") from None
        if C.ndim != 2 or C.shape[0] != C.shape[1] or C.size == 0 \
                or not np.all(np.isfinite(C)):
            raise EvalError("examtimetabling: conflict ماتریس مربعی "
                            "متناهی است")
        E = C.shape[0]
        if Pv.size != 1 or Pv.ravel()[0] < 1 \
                or Pv.ravel()[0] != int(Pv.ravel()[0]):
            raise EvalError("examtimetabling: nPeriods عدد صحیح مثبت "
                            "است")
        P = int(Pv.ravel()[0])
        if np.any(C < 0) or np.any(np.diag(C) != 0) \
                or not np.allclose(C, C.T):
            raise EvalError("examtimetabling: conflict نامنفی، متقارن "
                            "و قطر آن صفر است")
        size = np.ones(E)
        capacity = float(E)
        if len(a) >= 3:
            try:
                sv = np.asarray(H["as_array"](a[2]), dtype=float)
            except Exception:
                raise EvalError("examtimetabling: size باید عددی "
                                "باشد") from None
            if sv.ndim != 2 or sv.size != E or min(sv.shape) != 1 \
                    or not np.all(np.isfinite(sv)):
                raise EvalError("examtimetabling: size بردار اندازهٔ "
                                "هر امتحان است")
            size = sv.ravel()
            if np.any(size <= 0):
                raise EvalError("examtimetabling: اندازهٔ امتحان مثبت "
                                "است")
        if len(a) == 4:
            try:
                cv = np.asarray(H["as_array"](a[3]), dtype=float)
            except Exception:
                raise EvalError("examtimetabling: capacity باید عددی "
                                "باشد") from None
            if cv.size != 1 or not np.isfinite(cv.ravel()[0]) \
                    or cv.ravel()[0] <= 0:
                raise EvalError("examtimetabling: capacity اسکالر مثبت "
                                "است")
            capacity = float(cv.ravel()[0])
            if np.any(size > capacity):
                raise EvalError("examtimetabling: امتحانی بزرگ‌تر از "
                                "ظرفیت دوره جا نمی‌شود")
        pairs = [(i, j) for i in range(E) for j in range(i + 1, E)
                 if C[i, j] > 0]
        nvar = E * P + len(pairs) * P * (P - 1) // 2
        if nvar > 40000:
            raise EvalError("examtimetabling: مسئله بیش از حد بزرگ "
                            "است (سقف 40000 متغیر)")

        def xidx(e, t):
            return e * P + t

        zbase = E * P
        zidx = {}
        k = zbase
        for pi, (i, j) in enumerate(pairs):
            for t in range(P):
                for u in range(t + 1, P):
                    zidx[(pi, t, u)] = k
                    k += 1
        rows, cols, vals, lb, ub = [], [], [], [], []

        def add(terms, lo, hi):
            r = len(lb)
            for c, v in terms:
                rows.append(r)
                cols.append(c)
                vals.append(v)
            lb.append(lo)
            ub.append(hi)

        for e in range(E):
            add([(xidx(e, t), 1.0) for t in range(P)], 1, 1)
        for i, j in pairs:
            for t in range(P):
                add([(xidx(i, t), 1.0), (xidx(j, t), 1.0)], 0, 1)
        for t in range(P):
            add([(xidx(e, t), float(size[e])) for e in range(E)],
                0, capacity)
        c = np.zeros(nvar)
        for pi, (i, j) in enumerate(pairs):
            for t in range(P):
                for u in range(t + 1, P):
                    z = zidx[(pi, t, u)]
                    c[z] = C[i, j] / 2.0 ** (u - t - 1)
                    add([(z, 1.0), (xidx(i, t), -1.0),
                         (xidx(j, u), -1.0)], -1, np.inf)
                    add([(z, 1.0), (xidx(i, u), -1.0),
                         (xidx(j, t), -1.0)], -1, np.inf)

        from scipy.optimize import milp, LinearConstraint, Bounds
        from scipy import sparse
        A = sparse.coo_matrix((vals, (rows, cols)),
                              shape=(len(lb), nvar)).tocsc()
        res = milp(c, integrality=np.ones(nvar),
                   bounds=Bounds(np.zeros(nvar), np.ones(nvar)),
                   constraints=LinearConstraint(
                       A, np.array(lb, dtype=float),
                       np.array(ub, dtype=float)),
                   options={"time_limit": 60, "mip_rel_gap": 0.0})
        feasible = res.x is not None
        assign = np.zeros(E)
        if feasible:
            x = np.round(res.x)
            for e in range(E):
                assign[e] = int(np.argmax(x[e * P:(e + 1) * P])) + 1
            cost = 0.0
            for i, j in pairs:
                dist = abs(int(assign[i]) - int(assign[j]))
                cost += C[i, j] / 2.0 ** (dist - 1)
            load = np.array([size[assign == t + 1].sum()
                             for t in range(P)])
            violations = sum(
                1 for i, j in pairs if assign[i] == assign[j])
            violations += int(np.sum(load > capacity + 1e-9))
        else:
            cost = float("inf")
            load = np.zeros(P)
            violations = 0
        fields = ["cost", "load", "feasible", "optimal",
                  "violations"]
        row = {
            "cost": num(cost),
            "load": load.reshape(1, -1),
            "feasible": H["logical_scalar"](bool(feasible)),
            "optimal": H["logical_scalar"](
                bool(feasible and res.status == 0)),
            "violations": num(violations),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [assign.reshape(1, -1), info])

    return {"examtimetabling": (
        examtimetabling,
        "[assign, info] = examtimetabling(conflict, nPeriods, size, "
        "capacity)\n"
        "جدول امتحان: conflict(i,j) شمار دانشجویان مشترک دو امتحان "
        "است؛ امتحان‌های متعارض هرگز هم‌دوره نمی‌شوند و جمع اندازهٔ "
        "امتحان‌های هر دوره از capacity نمی‌گذرد. هزینهٔ نزدیکی "
        "کارتر کمینه می‌شود: جفت متعارض با فاصلهٔ dist دوره، "
        "conflict/2^(dist-1) می‌پردازد تا امتحان‌های هر دانشجو تا "
        "می‌شود از هم دور بیفتند. حل دقیق با برنامه‌ریزی عدد صحیح؛ "
        "assign دورهٔ هر امتحان و info هزینه، بار هر دوره و پرچم‌های "
        "شدنی و بهینگی را می‌دهد.\n"
        "مثال: [assign, info] = examtimetabling([0 5 3; 5 0 4; "
        "3 4 0], 3)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
