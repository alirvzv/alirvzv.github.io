"""Phase 251: exact 0/1 knapsack by dynamic programming (knap01)."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _vec(v, what):
        if H["text_of"](v) is not None:
            raise EvalError(f"knap01: {what} باید بردار عددی باشد، نه رشته")
        a = H["as_array"](v)
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                raise EvalError(f"knap01: {what} نباید مختلط باشد")
            a = a.real
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or min(a.shape) > 1:
            raise EvalError(f"knap01: {what} باید بردار سطری یا ستونی باشد")
        return a.reshape(-1)

    def knap01(it, a):
        if len(a) != 3:
            raise EvalError(
                "knap01 سه ورودی می‌خواهد: "
                "[best, items, weight, x] = knap01(weights, values, capacity)")
        w = _vec(a[0], "وزن‌ها (weights)")
        v = _vec(a[1], "ارزش‌ها (values)")
        cap_vec = _vec(a[2], "ظرفیت (capacity)")
        if cap_vec.size != 1:
            raise EvalError("knap01: ظرفیت باید یک عدد اسکالر باشد")
        cap_f = float(cap_vec[0])
        if w.size != v.size:
            raise EvalError(
                "knap01: شمار وزن‌ها و ارزش‌ها باید برابر باشد "
                f"({w.size} در برابر {v.size})")
        if not np.all(np.isfinite(w)) or not np.all(np.isfinite(v)) \
                or not np.isfinite(cap_f):
            raise EvalError("knap01: وزن، ارزش و ظرفیت باید متناهی باشند (نه Inf و نه NaN)")
        if np.any(w < 0):
            raise EvalError("knap01: وزن منفی نمی‌شود")
        if cap_f < 0:
            raise EvalError("knap01: ظرفیت منفی نمی‌شود")
        if np.any(w != np.floor(w)) or cap_f != np.floor(cap_f):
            raise EvalError(
                "knap01: برنامه‌ریزی پویا روی ظرفیت وزن‌ها و ظرفیت صحیح "
                "می‌خواهد؛ مقادیر کسری را در ضریب مشترک ضرب کن")
        cap = int(cap_f)
        n = int(w.size)
        # Guard the DP table size so a huge capacity cannot hang the VM.
        if (n + 1) * (cap + 1) > 20_000_000:
            raise EvalError(
                "knap01: جدول برنامه‌ریزی پویا بیش از اندازه بزرگ است "
                f"({n} قلم و ظرفیت {cap})؛ ظرفیت را کوچک‌تر کن")
        wi = [int(x) for x in w]
        # Zero-weight items never enter the table: a positive value is
        # always taken, a non-positive one never is (fewer items wins ties).
        x = np.zeros(n)
        base = 0.0
        table_items = []
        for i in range(n):
            if wi[i] == 0:
                if v[i] > 0:
                    x[i] = 1.0
                    base += float(v[i])
            else:
                table_items.append(i)
        m = len(table_items)
        # dp[k][c] = best value using the first k table items, capacity c.
        dp = np.zeros((m + 1, cap + 1))
        for k in range(1, m + 1):
            i = table_items[k - 1]
            prev, cur = dp[k - 1], dp[k]
            cur[:] = prev
            if wi[i] <= cap:
                cand = prev[:cap + 1 - wi[i]] + v[i]
                # Strict > keeps the earlier (fewer-item) solution on ties.
                better = cand > cur[wi[i]:]
                cur[wi[i]:] = np.where(better, cand, cur[wi[i]:])
        best = base + float(dp[m, cap]) if m else base
        if best < 0.0:
            best = 0.0
        # Backtrack: item k was taken iff dp changed at the remaining cap.
        c = cap
        for k in range(m, 0, -1):
            if dp[k, c] != dp[k - 1, c]:
                i = table_items[k - 1]
                x[i] = 1.0
                c -= wi[i]
        items = np.nonzero(x)[0] + 1
        weight = float(np.dot(w, x))
        items_row = items.reshape(1, -1).astype(float) if items.size \
            else np.empty((1, 0))
        return H["multi_out"](it, [
            np.array([[best]]), items_row, np.array([[weight]]),
            x.reshape(1, -1)])

    help_text = (
        "[best, items, weight, x] = knap01(weights, values, capacity)\n"
        "کوله‌پشتی صفر-یک دقیق با برنامه‌ریزی پویا روی ظرفیت: هر قلم یا "
        "برداشته می‌شود یا نه و وزن کل از capacity نمی‌گذرد. وزن‌ها و ظرفیت "
        "عدد صحیح نامنفی‌اند؛ ارزش می‌تواند منفی باشد و قلم بی‌وزنِ باارزش "
        "همیشه برداشته می‌شود. best بیشترین ارزش کل، items شمارهٔ قلم‌های "
        "برگزیده (یک‌مبنا)، weight وزن کل آن‌ها و x بردار دودویی انتخاب است؛ "
        "در تساوی ارزش، قلم کمتر ترجیح داده می‌شود. خروجی تکی همان best است.\n"
        "مثال: [best, items, weight, x] = knap01([2 3 4 5], [3 4 5 6], 5)")
    return {"knap01": (knap01, help_text, (3, 4),
                       "جعبه‌ابزار مهندسی صنایع")}
