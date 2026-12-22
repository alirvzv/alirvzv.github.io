"""Phase 325: uncapacitated facility location, exact.

pmedian (core) fixes the number of facilities; here opening a
facility costs f_j and the count is decided by the economics.
facilityloc solves the UFLP

    min sum_j f_j y_j + sum_i sum_j c_ij x_ij
    s.t. sum_j x_ij = 1,  x_ij <= y_j,  y_j in {0,1}, x >= 0

exactly as a MILP (HiGHS via scipy.optimize.milp), and also
solves the LP relaxation so info.lpBound and the integrality
gap certify how far the relaxation alone would mislead.
c_ij should already include customer demand weighting.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def mat(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"facilityloc: {name} باید عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"facilityloc: {name} باید عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(
                f"facilityloc: {name} ماتریس دوبعدی ناتهی می‌خواهد")
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"facilityloc: {name} مقدار نامتناهی یا NaN دارد")
        return a

    def facilityloc(it, a):
        if len(a) != 2:
            raise EvalError(
                "facilityloc دو ورودی می‌خواهد: "
                "[open, assign, cost, info] = facilityloc(f, C)")
        f = mat("f", a[0]).ravel()
        C = mat("C", a[1])
        n, m = C.shape
        if f.size != m:
            raise EvalError(
                f"facilityloc: f باید {m} مؤلفه داشته باشد، یکی "
                "برای هر سایت نامزد (ستون‌های C)")
        if np.any(f < 0):
            raise EvalError(
                "facilityloc: f هزینهٔ ثابت گشایش و نامنفی است")
        if np.any(C < 0):
            raise EvalError(
                "facilityloc: C هزینهٔ تخصیص و نامنفی است؛ سطرها "
                "مشتری و ستون‌ها سایت‌اند")
        from scipy.optimize import (milp, linprog, LinearConstraint,
                                    Bounds)
        # Variables: y (m), x (n*m, row-major customer-major).
        nv = m + n * m
        c = np.concatenate([f, C.ravel()])
        A_eq = np.zeros((n, nv))
        for i in range(n):
            A_eq[i, m + i * m:m + (i + 1) * m] = 1
        A_ub = np.zeros((n * m, nv))
        for i in range(n):
            for j in range(m):
                A_ub[i * m + j, j] = -1
                A_ub[i * m + j, m + i * m + j] = 1
        integrality = np.concatenate([np.ones(m), np.zeros(n * m)])
        r = milp(c, integrality=integrality,
                 bounds=Bounds(np.zeros(nv), np.ones(nv)),
                 constraints=[
                     LinearConstraint(A_eq, np.ones(n), np.ones(n)),
                     LinearConstraint(A_ub, -np.inf,
                                      np.zeros(n * m))])
        if not r.success:
            raise EvalError("facilityloc: حل MILP نشد")
        y = r.x[:m]
        x = r.x[m:].reshape(n, m)
        open_idx = [j for j in range(m) if y[j] > 0.5]
        assign = np.argmax(x, axis=1)
        # Recompute cost from the discrete solution itself.
        fixed = float(f[open_idx].sum())
        assign_cost = float(sum(C[i, assign[i]] for i in range(n)))
        cost = fixed + assign_cost
        rl = linprog(c, A_ub=A_ub, b_ub=np.zeros(n * m),
                     A_eq=A_eq, b_eq=np.ones(n),
                     bounds=[(0, 1)] * nv, method="highs")
        lp_bound = float(rl.fun) if rl.success else float("nan")
        info = H["StructArray"](
            ["fixedCost", "assignCost", "lpBound", "gap",
             "nOpen"],
            [[{"fixedCost": np.array([[fixed]]),
               "assignCost": np.array([[assign_cost]]),
               "lpBound": np.array([[lp_bound]]),
               "gap": np.array(
                   [[(cost - lp_bound) / cost if cost > 0 else 0.0]]),
               "nOpen": np.array([[float(len(open_idx))]])}]])
        return H["multi_out"](
            it, [np.array([[float(j + 1) for j in open_idx]]),
                 (assign + 1).astype(float).reshape(-1, 1),
                 np.array([[cost]]), info])

    help_text = (
        "[open, assign, cost, info] = facilityloc(f, C)\n"
        "مکان‌یابی تسهیلات بی‌ظرفیت با هزینهٔ ثابت، دقیق: f(j) "
        "هزینهٔ ثابت گشایش سایت نامزد j و C(i,j) هزینهٔ خدمت "
        "مشتری i از سایت j است (وزن تقاضای مشتری باید در C "
        "نشسته باشد)؛ سطرها مشتری و ستون‌ها سایت‌اند. برخلاف "
        "pmedian که شمار تسهیلات از پیش ثابت است، اینجا شمار "
        "گشایش از اقتصاد مسئله درمی‌آید: مدل MILP گشایش دودویی و "
        "تخصیص هر مشتری به یک سایت گشوده را با مجموع هزینهٔ ثابت "
        "و تخصیص کمینه می‌کند و دقیق با HiGHS حل می‌شود. open "
        "شمارهٔ سایت‌های گشوده، assign(i) سایت مشتری i و cost "
        "مجموع بهینه است؛ info.lpBound کران آزادسازی LP و "
        "info.gap فاصلهٔ نسبی آن تا بهینهٔ صحیح است تا معلوم شود "
        "آزادسازی به‌تنهایی چقدر گمراه می‌کند. خروجی تکی همان "
        "open است.\n"
        "مثال: [open, assign, cost] = facilityloc([10 10 10], "
        "[1 9 9; 9 1 9; 9 9 1])")
    return {"facilityloc": (facilityloc, help_text, (2, 4),
                             "جعبه‌ابزار مهندسی صنایع")}
