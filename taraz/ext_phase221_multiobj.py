"""Phase 221: multiobjective LP by the augmented epsilon-constraint
method (Mavrotas). Each row of C is one objective to minimise; the
first objective is optimised while the others are capped at epsilon
levels swept over a grid between the ideal and payoff-nadir values.
The small augmentation term rewards slack in the capped objectives,
so returned points are properly Pareto-optimal, not merely weak."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def mat(name, v, allow_empty=False):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"multiobj: {name} باید ماتریس عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"multiobj: {name} باید ماتریس عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or (a.size == 0 and not allow_empty):
            raise EvalError(f"multiobj: {name} ماتریس دوبعدی ناتهی می‌خواهد")
        if a.size and not np.all(np.isfinite(a)):
            raise EvalError(f"multiobj: {name} مقدار نامتناهی یا NaN دارد")
        return a

    def vec(name, v, n, default):
        if v is None:
            return np.array(default, dtype=float)
        a = mat(name, v, allow_empty=True)
        if a.size == 0:
            return np.array(default, dtype=float)
        if a.size != n:
            raise EvalError(
                f"multiobj: {name} باید {n} مؤلفه داشته باشد")
        a = a.ravel().astype(float)
        if np.any(np.isnan(a)):
            raise EvalError(f"multiobj: {name} NaN دارد")
        return a

    def multiobj(it, a):
        if len(a) < 3:
            raise EvalError(
                "multiobj دست‌کم سه ورودی می‌خواهد: "
                "[X, F, info] = multiobj(C, A, b, lb, ub)")
        from scipy.optimize import linprog
        C = mat("C", a[0])
        k, n = C.shape
        if k < 2:
            raise EvalError(
                "multiobj دست‌کم دو هدف می‌خواهد؛ سطرهای C هدف‌ها هستند")
        A = mat("A", a[1], allow_empty=True)
        b = mat("b", a[2], allow_empty=True).ravel()
        if A.size == 0:
            if b.size:
                raise EvalError("multiobj: با A تهی، b هم باید تهی باشد")
            A = np.zeros((0, n)); b = np.zeros(0)
        elif A.shape[1] != n or A.shape[0] != b.size:
            raise EvalError(
                "multiobj: ابعاد A و b با شمار متغیرهای C نمی‌خواند")
        lb = vec("lb", a[3] if len(a) > 3 else None, n,
                 np.zeros(n))
        ub = vec("ub", a[4] if len(a) > 4 else None, n,
                 np.full(n, np.inf))
        if np.any(lb > ub):
            raise EvalError("multiobj: کران پایین از کران بالا بزرگ‌تر است")
        rest = list(a[5:])
        # lb/ub may be skipped only via [] positionally; name-value
        # pairs follow the five positional slots.
        opts = H["name_value"](
            "multiobj", rest, ["Grid", "Aeq", "Beq"]) if rest else {}
        grid = 5
        if "Grid" in opts:
            g = H["scalar"](opts["Grid"])
            if g != int(g) or not 2 <= g <= 21:
                raise EvalError(
                    "multiobj: Grid عدد صحیح میان 2 و 21 است")
            grid = int(g)
        if grid ** (k - 1) > 625:
            raise EvalError(
                "multiobj: شبکهٔ اپسیلون بیش از 625 نقطه می‌شود؛ "
                "Grid را کم کن")
        Aeq = beq = None
        if ("Aeq" in opts) != ("Beq" in opts):
            raise EvalError(
                "multiobj: Aeq و Beq باید با هم داده شوند")
        if "Aeq" in opts:
            Aeq = mat("Aeq", opts["Aeq"], allow_empty=True)
            beq = mat("Beq", opts["Beq"], allow_empty=True).ravel()
            if Aeq.size == 0:
                Aeq = beq = None
            elif Aeq.shape[1] != n or Aeq.shape[0] != beq.size:
                raise EvalError(
                    "multiobj: ابعاد Aeq و Beq با C نمی‌خواند")
        bounds = [(None if np.isneginf(lo) else lo,
                   None if np.isposinf(hi) else hi)
                  for lo, hi in zip(lb, ub)]

        def solve(c, A_ub, b_ub, A_eq, b_eq, bnds):
            r = linprog(c, A_ub=A_ub if len(b_ub) else None,
                        b_ub=b_ub if len(b_ub) else None,
                        A_eq=A_eq, b_eq=b_eq, bounds=bnds,
                        method="highs")
            return r

        # Payoff table: minimise each objective on its own.
        payoff = np.zeros((k, k))
        for i in range(k):
            r = solve(C[i], A, b, Aeq, beq, bounds)
            if not r.success:
                raise EvalError(
                    "multiobj: ناحیهٔ شدنی تهی یا نامحدود است؛ "
                    f"هدف {i + 1} بهینهٔ متناهی ندارد")
            payoff[i] = C @ r.x
        ideal = np.diag(payoff).copy()
        nadir = payoff.max(axis=0)
        span = np.maximum(nadir - ideal, 0.0)
        # Sweep epsilon for objectives 2..k (augmented form with
        # slack variables s_j: f_j + s_j = eps_j, reward s_j/span_j).
        import itertools
        levels = [np.linspace(ideal[j], nadir[j], grid)
                  if span[j] > 1e-12 else np.array([nadir[j]])
                  for j in range(1, k)]
        aug = 1e-4
        c_aug = np.concatenate(
            [C[0], [-aug / span[j] if span[j] > 1e-12 else 0.0
                    for j in range(1, k)]])
        A_aug = np.hstack([A, np.zeros((A.shape[0], k - 1))]) \
            if A.shape[0] else np.zeros((0, n + k - 1))
        cap_rows = np.hstack([C[1:], np.eye(k - 1)])
        A_eq_base = None
        if Aeq is not None:
            A_eq_base = np.hstack(
                [Aeq, np.zeros((Aeq.shape[0], k - 1))])
        bnds_aug = bounds + [(0, None)] * (k - 1)
        sols, fs = [], []
        n_solved = 0
        for eps in itertools.product(*levels):
            A_eq = cap_rows if A_eq_base is None else np.vstack(
                [A_eq_base, cap_rows])
            b_eq = np.array(eps) if Aeq is None else np.concatenate(
                [beq, eps])
            r = solve(c_aug, A_aug, b, A_eq, b_eq, bnds_aug)
            n_solved += 1
            if not r.success:
                continue
            x = r.x[:n]
            sols.append(x)
            fs.append(C @ x)
        if not sols:
            raise EvalError(
                "multiobj: هیچ نقطهٔ شدنی روی شبکهٔ اپسیلون یافت نشد")
        X = np.array(sols); F = np.array(fs)
        # Drop duplicates, then keep nondominated rows.
        keep = []
        for i in range(len(F)):
            if any(np.allclose(F[i], F[j], atol=1e-9)
                   for j in keep):
                continue
            keep.append(i)
        X, F = X[keep], F[keep]
        mask = np.ones(len(F), dtype=bool)
        for i in range(len(F)):
            for j in range(len(F)):
                if i != j and np.all(F[j] <= F[i] + 1e-9) and \
                        np.any(F[j] < F[i] - 1e-9):
                    mask[i] = False
                    break
        X, F = X[mask], F[mask]
        order = np.lexsort(tuple(F[:, j] for j in
                                 range(k - 1, -1, -1)))
        X, F = X[order], F[order]
        info = H["StructArray"](
            ["ideal", "nadir", "nSolved", "nPareto", "grid"],
            [[{"ideal": ideal.reshape(1, -1),
               "nadir": nadir.reshape(1, -1),
               "nSolved": np.array([[float(n_solved)]]),
               "nPareto": np.array([[float(len(F))]]),
               "grid": np.array([[float(grid)]])}]])
        return H["multi_out"](it, [X, F, info])

    help_text = (
        "[X, F, info] = multiobj(C, A, b, lb, ub, 'Grid', g, "
        "'Aeq', Aeq, 'Beq', beq)\n"
        "برنامه‌ریزی خطی چندهدفه با روش اپسیلون‌قید افزوده: هر سطر C "
        "یک هدف برای کمینه‌سازی است، A*x<=b و lb<=x<=ub (تهی یعنی "
        "بی‌قید؛ lb پیش‌فرض صفر و ub پیش‌فرض بی‌نهایت). نخست جدول "
        "بازده با کمینه‌سازی تک‌تک هدف‌ها ساخته می‌شود تا نقطهٔ "
        "آرمانی و نادیر تقریبی به دست آید، سپس هدف نخست با سقف "
        "اپسیلون بر بقیهٔ هدف‌ها روی شبکه‌ای g نقطه‌ای در هر بُعد "
        "(پیش‌فرض 5) حل می‌شود و جملهٔ افزودهٔ کوچک اسلک سقف‌ها را "
        "پاداش می‌دهد تا نقاط پارتوی واقعی برگردند، نه ضعیف. X "
        "سطرهای جواب و F مقدار هدف‌های متناظر، مرتب بر هدف نخست و "
        "پالوده از نقاط مغلوب و تکراری است؛ info نقطهٔ آرمانی، "
        "نادیر، شمار حل‌ها و شمار نقاط پارتو را دارد. خروجی تکی "
        "همان X است.\n"
        "مثال: [X, F] = multiobj([1 0; 0 1], [-1 -1], -1, "
        "[0 0], [1 1])")
    return {"multiobj": (multiobj, help_text, (-1, 3),
                         "جعبه‌ابزار مهندسی صنایع")}
