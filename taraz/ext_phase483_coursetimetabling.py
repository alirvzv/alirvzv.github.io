"""Phase 483: university course timetabling (coursetimetabling).

coursetimetabling(lectures, students, roomCap, conflict, nSlots,
slotCost): course c needs lectures(c) meetings for students(c)
students; room r holds roomCap(r); conflict(i,j) > 0 means courses
i and j share a teacher or a student curriculum and cannot meet in
the same slot.  Hard rules: every lecture placed, at most one
lecture of a course per slot, at most one course per room per slot,
room capacity respected.  Objective: wasted seats
sum (roomCap - students) over placed lectures, plus the optional
per-slot preference cost slotCost(s) per lecture (prefer mornings,
avoid Fridays).  Exact binary program (HiGHS via scipy.optimize.milp).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"coursetimetabling: {what} باید عددی "
                            "باشد") from None
        if a.ndim != 2 or a.size == 0 or min(a.shape) != 1 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"coursetimetabling: {what} بردار عددی "
                            "ناتهی و متناهی است")
        return a.ravel()

    def coursetimetabling(it, a):
        if not 5 <= len(a) <= 6:
            raise EvalError("coursetimetabling پنج یا شش ورودی "
                            "می‌خواهد: [assign, info] = "
                            "coursetimetabling(lectures, students, "
                            "roomCap, conflict, nSlots, slotCost)")
        lectures = vec(a[0], "lectures")
        students = vec(a[1], "students")
        room_cap = vec(a[2], "roomCap")
        C = len(lectures)
        R = len(room_cap)
        if len(students) != C:
            raise EvalError("coursetimetabling: lectures و students "
                            "هم‌اندازه‌اند")
        try:
            conflict = np.asarray(H["as_array"](a[3]), dtype=float)
            sv = np.asarray(H["as_array"](a[4]), dtype=float)
        except Exception:
            raise EvalError("coursetimetabling: conflict و nSlots "
                            "باید عددی باشند") from None
        if conflict.shape != (C, C) \
                or not np.all(np.isfinite(conflict)):
            raise EvalError("coursetimetabling: conflict ماتریس "
                            "درس×درس است")
        if sv.size != 1 or sv.ravel()[0] < 1 \
                or sv.ravel()[0] != int(sv.ravel()[0]):
            raise EvalError("coursetimetabling: nSlots عدد صحیح مثبت "
                            "است")
        S = int(sv.ravel()[0])
        slot_cost = np.zeros(S)
        if len(a) == 6:
            slot_cost = vec(a[5], "slotCost")
            if len(slot_cost) != S:
                raise EvalError("coursetimetabling: slotCost هم‌اندازهٔ "
                                "nSlots است")
        if np.any(lectures < 1) \
                or np.any(lectures != np.round(lectures)) \
                or np.any(students <= 0) or np.any(room_cap <= 0):
            raise EvalError("coursetimetabling: شمار سخنرانی صحیح "
                            "مثبت و دانشجو و ظرفیت مثبت‌اند")
        if np.any(lectures > S):
            raise EvalError("coursetimetabling: سخنرانی‌های یک درس از "
                            "شمار بازه‌ها بیشتر است")
        if np.any(np.max(room_cap) < students):
            raise EvalError("coursetimetabling: درسی بزرگ‌تر از همهٔ "
                            "کلاس‌ها جا نمی‌شود")
        lectures = lectures.astype(int)
        pairs = [(i, j) for i in range(C) for j in range(i + 1, C)
                 if conflict[i, j] > 0 or conflict[j, i] > 0]
        # Variables only for (course, slot, room) that fit.
        var_list = [(c, s, r) for c in range(C) for s in range(S)
                    for r in range(R) if room_cap[r] >= students[c]]
        if len(var_list) > 30000:
            raise EvalError("coursetimetabling: مسئله بیش از حد بزرگ "
                            "است (سقف 30000 متغیر)")
        vindex = {v: k for k, v in enumerate(var_list)}
        rows, cols, vals, lb, ub = [], [], [], [], []

        def add(terms, lo, hi):
            r = len(lb)
            for c, v in terms:
                rows.append(r)
                cols.append(c)
                vals.append(v)
            lb.append(lo)
            ub.append(hi)

        for c in range(C):  # all lectures placed
            add([(vindex[v], 1.0) for v in var_list if v[0] == c],
                lectures[c], lectures[c])
            for s in range(S):  # at most one lecture per slot
                terms = [(vindex[v], 1.0) for v in var_list
                         if v[0] == c and v[1] == s]
                if terms:
                    add(terms, 0, 1)
        for s in range(S):  # one course per room per slot
            for r in range(R):
                terms = [(vindex[v], 1.0) for v in var_list
                         if v[1] == s and v[2] == r]
                if terms:
                    add(terms, 0, 1)
        for i, j in pairs:  # conflicting courses never share a slot
            for s in range(S):
                terms = [(vindex[v], 1.0) for v in var_list
                         if v[1] == s and v[0] in (i, j)]
                if terms:
                    add(terms, 0, 1)
        cvec = np.array([room_cap[r] - students[c] + slot_cost[s]
                         for c, s, r in var_list])

        from scipy.optimize import milp, LinearConstraint, Bounds
        from scipy import sparse
        A = sparse.coo_matrix((vals, (rows, cols)),
                              shape=(len(lb), len(var_list))).tocsc()
        res = milp(cvec, integrality=np.ones(len(var_list)),
                   bounds=Bounds(np.zeros(len(var_list)),
                                 np.ones(len(var_list))),
                   constraints=LinearConstraint(
                       A, np.array(lb, dtype=float),
                       np.array(ub, dtype=float)),
                   options={"time_limit": 60, "mip_rel_gap": 0.0})
        feasible = res.x is not None
        assign = np.zeros((C, S))
        if feasible:
            x = np.round(res.x)
            for k, (c, s, r) in enumerate(var_list):
                if x[k] > 0.5:
                    assign[c, s] = r + 1
            wasted = float(sum(room_cap[int(assign[c, s]) - 1]
                               - students[c]
                               for c in range(C) for s in range(S)
                               if assign[c, s] > 0))
            cost = wasted + float(sum(
                slot_cost[s] for c in range(C) for s in range(S)
                if assign[c, s] > 0))
            violations = 0
            for c in range(C):
                if np.sum(assign[c] > 0) != lectures[c]:
                    violations += 1
            for s in range(S):
                rooms = [assign[c, s] for c in range(C)
                         if assign[c, s] > 0]
                if len(rooms) != len(set(rooms)):
                    violations += 1
                for i, j in pairs:
                    if assign[i, s] > 0 and assign[j, s] > 0:
                        violations += 1
        else:
            wasted = cost = float("inf")
            violations = 0
        fields = ["cost", "wastedSeats", "feasible", "optimal",
                  "violations"]
        row = {
            "cost": num(cost),
            "wastedSeats": num(wasted),
            "feasible": H["logical_scalar"](bool(feasible)),
            "optimal": H["logical_scalar"](
                bool(feasible and res.status == 0)),
            "violations": num(violations),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [assign, info])

    return {"coursetimetabling": (
        coursetimetabling,
        "[assign, info] = coursetimetabling(lectures, students, "
        "roomCap, conflict, nSlots, slotCost)\n"
        "جدول درس دانشگاهی: درس c به lectures(c) جلسه برای students(c) "
        "دانشجو نیاز دارد، کلاس r ظرفیت roomCap(r) دارد و "
        "conflict(i,j)>0 یعنی دو درس استاد یا برنامهٔ مشترک دارند و "
        "هم‌بازه نمی‌شوند. همهٔ جلسه‌ها چیده می‌شوند، هر درس در هر "
        "بازه حداکثر یک جلسه و هر کلاس در هر بازه حداکثر یک درس دارد؛ "
        "صندلی خالی و هزینهٔ ترجیح بازهٔ اختیاری slotCost کمینه "
        "می‌شود. assign(c,s) شمارهٔ کلاس یا صفر است و info هزینه، "
        "صندلی خالی و پرچم‌های شدنی و بهینگی را می‌دهد.\n"
        "مثال: [assign, info] = coursetimetabling([2 2 1], "
        "[30 45 20], [30 50], [0 1 0; 1 0 1; 0 1 0], 4)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
