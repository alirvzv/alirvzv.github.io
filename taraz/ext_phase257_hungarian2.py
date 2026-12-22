"""Phase 257: Hungarian assignment, forbidden + rectangular (hungarian2)."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def hungarian2(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "hungarian2 یک یا دو ورودی می‌خواهد: "
                "[pairs, total, assign, info] = hungarian2(cost, 'max')")
        if H["text_of"](a[0]) is not None:
            raise EvalError("hungarian2: cost باید ماتریس عددی باشد، نه رشته")
        C = H["as_array"](a[0])
        if np.iscomplexobj(C):
            if np.any(C.imag != 0):
                raise EvalError("hungarian2: cost نباید مختلط باشد")
            C = C.real
        C = np.asarray(C, dtype=float)
        if C.ndim != 2 or C.size == 0:
            raise EvalError("hungarian2: cost باید ماتریس ناتهی باشد")
        if np.any(np.isnan(C)):
            raise EvalError(
                "hungarian2: cost نباید NaN داشته باشد؛ خانهٔ ممنوع را "
                "با Inf نشان بده (در حالت 'max' با -Inf)")
        maximize = False
        if len(a) == 2:
            text = H["text_of"](a[1])
            if text is None or text.strip().lower() not in ("min", "max"):
                raise EvalError(
                    "hungarian2: ورودی دوم یکی از 'min' و 'max' است")
            maximize = text.strip().lower() == "max"
        rows, cols = C.shape
        # Forbidden cells: +Inf when minimizing, -Inf when maximizing.
        forbidden = (C == -np.inf) if maximize else (C == np.inf)
        if np.any(C == np.inf) and maximize:
            raise EvalError(
                "hungarian2: در حالت 'max' سود Inf معنا ندارد؛ خانهٔ "
                "ممنوع -Inf است")
        if np.any(C == -np.inf) and not maximize:
            raise EvalError(
                "hungarian2: هزینهٔ -Inf معنا ندارد؛ خانهٔ ممنوع Inf است")
        finite = C[~forbidden]
        if finite.size == 0:
            raise EvalError(
                "hungarian2: همهٔ خانه‌ها ممنوع‌اند و تخصیصی نیست")
        # Work matrix for minimization, padded to square with dummy
        # zero-cost rows/columns; forbidden cells get a penalty larger
        # than any feasible total, so they are used only if unavoidable.
        work = -C if maximize else C.copy()
        lo = float(np.min(work[~forbidden]))
        hi = float(np.max(work[~forbidden]))
        shift = -lo if lo < 0 else 0.0
        span = (hi + shift) * (max(rows, cols) + 1) + 1.0
        n = max(rows, cols)
        M = np.zeros((n, n))
        block = np.where(forbidden, span, work + shift)
        M[:rows, :cols] = block
        # Jonker-Volgenant / Hungarian potentials, O(n^3), 1-based inner.
        u = np.zeros(n + 1)
        v = np.zeros(n + 1)
        p = np.zeros(n + 1, dtype=int)    # p[j] = row matched to column j
        way = np.zeros(n + 1, dtype=int)
        for i in range(1, n + 1):
            p[0] = i
            j0 = 0
            minv = np.full(n + 1, np.inf)
            used = np.zeros(n + 1, dtype=bool)
            while True:
                used[j0] = True
                i0 = p[j0]
                delta = np.inf
                j1 = -1
                for j in range(1, n + 1):
                    if used[j]:
                        continue
                    cur = M[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
                for j in range(n + 1):
                    if used[j]:
                        u[p[j]] += delta
                        v[j] -= delta
                    else:
                        minv[j] -= delta
                j0 = j1
                if p[j0] == 0:
                    break
            while j0:
                j1 = way[j0]
                p[j0] = p[j1]
                j0 = j1
        assign = np.zeros(rows, dtype=int)
        for j in range(1, n + 1):
            i = p[j]
            if 1 <= i <= rows and j <= cols:
                assign[i - 1] = j
        pairs = []
        for i in range(rows):
            if assign[i] > 0:
                if forbidden[i, assign[i] - 1]:
                    raise EvalError(
                        "hungarian2: تخصیص شدنی نیست؛ خانه‌های ممنوع "
                        "سمت کوچک‌تر را کامل نمی‌پوشانند")
                pairs.append((i + 1, int(assign[i])))
        need = min(rows, cols)
        if len(pairs) < need:
            raise EvalError(
                "hungarian2: تخصیص شدنی نیست؛ خانه‌های ممنوع "
                "سمت کوچک‌تر را کامل نمی‌پوشانند")
        total = float(sum(C[i - 1, j - 1] for i, j in pairs))
        info = H["StructArray"](
            ["nAssigned", "nForbidden", "mode"],
            [[{"nAssigned": np.array([[float(len(pairs))]]),
               "nForbidden": np.array(
                   [[float(np.count_nonzero(forbidden))]]),
               "mode": "max" if maximize else "min"}]])
        pairs_mat = np.array(pairs, dtype=float)
        return H["multi_out"](it, [
            pairs_mat, np.array([[total]]),
            assign.reshape(1, -1).astype(float), info])

    help_text = (
        "[pairs, total, assign, info] = hungarian2(cost, 'max')\n"
        "مسئلهٔ تخصیص با الگوریتم مجارستانی (پتانسیل‌ها، O(n^3)): "
        "cost(i,j) هزینهٔ سپردن سطر i به ستون j است و Inf یعنی آن خانه "
        "ممنوع است. ماتریس می‌تواند مستطیلی باشد؛ سمت کوچک‌تر کامل تخصیص "
        "می‌یابد و از سمت بزرگ‌تر به همان شمار برگزیده می‌شود. اگر خانه‌های "
        "ممنوع تخصیص کامل را ناممکن کنند خطاست، نه جواب نیم‌بند. با 'max' "
        "مجموع بیشینه می‌شود (مثل ماتریس سود) و آنگاه خانهٔ ممنوع -Inf "
        "است. pairs سطرهای [row col] یک‌مبنا، total مجموع هزینهٔ خانه‌های "
        "برگزیده، assign(i) ستون سطر i است (0 یعنی بی‌تخصیص) و info "
        "ساختار nAssigned/nForbidden/mode است. خروجی تکی همان pairs است.\n"
        "مثال: [pairs, total, assign] = hungarian2([9 2 inf; 6 4 3])")
    return {"hungarian2": (hungarian2, help_text, (-1, 4),
                           "جعبه‌ابزار مهندسی صنایع")}
