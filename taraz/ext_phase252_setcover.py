"""Phase 252: greedy (weighted) set cover with an LP bound (setcover)."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _mat(v, what):
        if H["text_of"](v) is not None:
            raise EvalError(f"setcover: {what} باید ماتریس عددی باشد، نه رشته")
        a = H["as_array"](v)
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                raise EvalError(f"setcover: {what} نباید مختلط باشد")
            a = a.real
        return np.asarray(a, dtype=float)

    def setcover(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "setcover یک یا دو ورودی می‌خواهد: "
                "[chosen, totalCost, info] = setcover(A, cost)")
        A = _mat(a[0], "ماتریس پوشش A")
        if A.ndim != 2 or A.size == 0:
            raise EvalError(
                "setcover: A باید ماتریس ناتهی باشد؛ A(i,j)=1 یعنی "
                "مجموعهٔ j عنصر i را می‌پوشاند")
        if not np.all(np.isfinite(A)) or np.any((A != 0) & (A != 1)):
            raise EvalError("setcover: درایه‌های A فقط 0 یا 1 می‌شوند")
        m, n = A.shape
        if len(a) == 2:
            c = _mat(a[1], "هزینه‌ها (cost)")
            if c.ndim != 2 or min(c.shape) > 1 or c.size != n:
                raise EvalError(
                    f"setcover: cost باید برداری با {n} درایه باشد "
                    "(هزینهٔ هر مجموعه)")
            cost = c.reshape(-1)
        else:
            cost = np.ones(n)
        if not np.all(np.isfinite(cost)) or np.any(cost <= 0):
            raise EvalError("setcover: هزینهٔ هر مجموعه باید مثبت و متناهی باشد")
        uncovered_rows = np.nonzero(A.sum(axis=1) == 0)[0]
        if uncovered_rows.size:
            raise EvalError(
                "setcover: عنصر "
                + "، ".join(str(int(i) + 1) for i in uncovered_rows)
                + " در هیچ مجموعه‌ای نیست و پوشش ناممکن است")
        # Greedy: cheapest cost per newly covered element; ties go to the
        # cheaper set, then to the smaller index (deterministic).
        remaining = np.ones(m, dtype=bool)
        chosen = []
        while remaining.any():
            gain = (A[remaining] > 0).sum(axis=0)
            ratio = np.where(gain > 0, cost / np.maximum(gain, 1), np.inf)
            best_ratio = ratio.min()
            cand = np.nonzero(ratio <= best_ratio * (1 + 1e-12))[0]
            j = int(cand[np.argmin(cost[cand] * (n + 1) + cand)])
            chosen.append(j)
            remaining &= ~(A[:, j] > 0)
        total = float(cost[chosen].sum())
        # Lower bound: LP relaxation min cost'x s.t. A x >= 1, 0<=x<=1.
        lower = float("nan")
        try:
            from scipy.optimize import linprog
            res = linprog(cost, A_ub=-A, b_ub=-np.ones(m),
                          bounds=(0, 1), method="highs")
            if res.success:
                lower = float(res.fun)
        except Exception:
            lower = float("nan")
        if not np.isfinite(lower) or lower <= 0:
            # Fallback bound: the dearest element's cheapest covering set.
            lower = float(max(cost[A[i] > 0].min() for i in range(m)))
        max_set = int(A.sum(axis=0).max())
        guarantee = float(sum(1.0 / k for k in range(1, max_set + 1)))
        info = H["StructArray"](
            ["nElements", "nSets", "covered", "lowerBound", "ratio",
             "guarantee", "maxSetSize"],
            [[{"nElements": np.array([[float(m)]]),
               "nSets": np.array([[float(n)]]),
               "covered": np.array([[float(m)]]),
               "lowerBound": np.array([[lower]]),
               "ratio": np.array([[total / lower]]),
               "guarantee": np.array([[guarantee]]),
               "maxSetSize": np.array([[float(max_set)]])}]])
        chosen_row = np.array([[j + 1 for j in chosen]], dtype=float)
        return H["multi_out"](it, [chosen_row, np.array([[total]]), info])

    help_text = (
        "[chosen, totalCost, info] = setcover(A, cost)\n"
        "پوشش مجموعهٔ حریصانهٔ وزن‌دار: A(i,j)=1 یعنی مجموعهٔ j عنصر i را "
        "می‌پوشاند و cost(j) هزینهٔ آن مجموعه است (پیش‌فرض همه یک). هر گام "
        "مجموعه‌ای با کمترین هزینه به‌ازای هر عنصر تازه‌پوشیده برگزیده "
        "می‌شود تا همهٔ عناصر پوشیده شوند؛ عنصر بی‌مجموعه خطاست. chosen "
        "شمارهٔ مجموعه‌ها به ترتیب گزینش و totalCost مجموع هزینه است. "
        "info ساختار nElements/nSets/covered/lowerBound/ratio/guarantee/"
        "maxSetSize است: lowerBound کران پایین آسایش خطی (LP) و ratio نسبت "
        "هزینهٔ حریصانه به آن کران و guarantee کران نظری H(d) با d اندازهٔ "
        "بزرگ‌ترین مجموعه است. خروجی تکی همان chosen است.\n"
        "مثال: [chosen, totalCost, info] = setcover([1 1 0; 1 0 1; 0 1 1], [2 2 2])")
    return {"setcover": (setcover, help_text, (-1, 3),
                         "جعبه‌ابزار مهندسی صنایع")}
