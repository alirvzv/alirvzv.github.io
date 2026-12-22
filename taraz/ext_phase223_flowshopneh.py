"""Phase 223: permutation flow-shop heuristics. flowshopneh is the
NEH heuristic (Nawaz-Enscore-Ham): jobs in decreasing total
processing time, each inserted at the position minimising the
partial makespan. flowshopcds is Campbell-Dudek-Smith: m-1 Johnson
problems on aggregated first-k / last-k machine times, best kept.
Both return the job sequence, its makespan and the completion-time
matrix in sequence order."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def proc(fname, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{fname}: P باید ماتریس عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"{fname}: P باید ماتریس عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(
                f"{fname}: P ماتریس دوبعدی ناتهی می‌خواهد، سطرها "
                "کار و ستون‌ها ماشین")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{fname}: P مقدار نامتناهی یا NaN دارد")
        if np.any(a < 0):
            raise EvalError(f"{fname}: زمان پردازش منفی نمی‌شود")
        return a

    def completion(P, seq):
        """Completion matrix for 0-based seq; last cell = makespan."""
        C = np.zeros((len(seq), P.shape[1]))
        for i, job in enumerate(seq):
            for j in range(P.shape[1]):
                up = C[i - 1, j] if i else 0.0
                left = C[i, j - 1] if j else 0.0
                C[i, j] = max(up, left) + P[job, j]
        return C

    def makespan(P, seq):
        return completion(P, seq)[-1, -1] if seq else 0.0

    def finish(it, P, seq):
        C = completion(P, seq)
        return H["multi_out"](it, [
            np.array([[float(j + 1) for j in seq]]),
            np.array([[C[-1, -1]]]), C])

    def neh(it, a):
        if len(a) != 1:
            raise EvalError(
                "flowshopneh یک ورودی می‌خواهد: "
                "[seq, makespan, C] = flowshopneh(P)")
        P = proc("flowshopneh", a[0])
        # Decreasing total time; ties keep the lower job index first
        # (stable, deterministic).
        order = sorted(range(P.shape[0]),
                       key=lambda j: (-P[j].sum(), j))
        seq = []
        for job in order:
            best_pos, best_ms = 0, None
            for pos in range(len(seq) + 1):
                cand = seq[:pos] + [job] + seq[pos:]
                ms = makespan(P, cand)
                if best_ms is None or ms < best_ms - 1e-12:
                    best_pos, best_ms = pos, ms
            seq.insert(best_pos, job)
        return finish(it, P, seq)

    def cds(it, a):
        if len(a) != 1:
            raise EvalError(
                "flowshopcds یک ورودی می‌خواهد: "
                "[seq, makespan, C] = flowshopcds(P)")
        P = proc("flowshopcds", a[0])
        n, m = P.shape
        if m == 1:
            # One machine: every order has the same makespan; SPT
            # also minimises mean flow time.
            seq = sorted(range(n), key=lambda j: (P[j, 0], j))
            return finish(it, P, seq)
        best_seq, best_ms = None, None
        for k in range(1, m):
            agg_a = P[:, :k].sum(axis=1)
            agg_b = P[:, m - k:].sum(axis=1)
            # Johnson: a<=b first by rising a, then by falling b.
            first = sorted((j for j in range(n)
                            if agg_a[j] <= agg_b[j]),
                           key=lambda j: (agg_a[j], j))
            second = sorted((j for j in range(n)
                             if agg_a[j] > agg_b[j]),
                            key=lambda j: (-agg_b[j], j))
            seq = first + second
            ms = makespan(P, seq)
            if best_ms is None or ms < best_ms - 1e-12:
                best_seq, best_ms = seq, ms
        return finish(it, P, best_seq)

    def help_for(fname, body):
        return (f"[seq, makespan, C] = {fname}(P)\n{body}\n"
                f"مثال: [seq, makespan] = {fname}([3 2; 2 4; 4 1])")

    return {
        "flowshopneh": (neh, help_for(
            "flowshopneh",
            "زمان‌بندی جریان‌کارگاهی جایگشتی با ابتکار NEH "
            "(نواز-انسکور-هم): P(i,j) زمان پردازش کار i روی ماشین "
            "j است و همهٔ کارها یک ترتیب مشترک روی همهٔ ماشین‌ها "
            "دارند. کارها به ترتیب نزولی مجموع زمان پردازش وارد "
            "می‌شوند و هر کار در جایگاهی می‌نشیند که makespan جزئی "
            "دنبالهٔ فعلی را کمینه کند (تساوی: چپ‌ترین جایگاه). seq "
            "ترتیب کارها با شمارهٔ 1-مبنا، makespan زمان اتمام کل و "
            "C(i,j) زمان اتمام کار iاُم دنباله روی ماشین j است. "
            "خروجی تکی همان seq است."),
            (1, 3), "جعبه‌ابزار مهندسی صنایع"),
        "flowshopcds": (cds, help_for(
            "flowshopcds",
            "زمان‌بندی جریان‌کارگاهی جایگشتی با روش CDS "
            "(کمبل-دودک-اسمیت): P(i,j) زمان پردازش کار i روی ماشین "
            "j است. برای هر k از 1 تا m-1 یک مسئلهٔ دو ماشینهٔ "
            "جانسون با زمان‌های تجمیعی k ماشین نخست و k ماشین آخر "
            "ساخته و حل می‌شود و دنباله‌ای با کمترین makespan واقعی "
            "روی هر m ماشین برگزیده می‌شود؛ با یک ماشین ترتیب SPT "
            "برمی‌گردد. seq ترتیب کارها با شمارهٔ 1-مبنا و C زمان "
            "اتمام در ترتیب دنباله است. خروجی تکی همان seq است."),
            (1, 3), "جعبه‌ابزار مهندسی صنایع"),
    }
