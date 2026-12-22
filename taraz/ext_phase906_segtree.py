"""Phase 906: lazy segment tree (segtree).

Range-add, range-sum and range-min over an array, with lazy
propagation: an update that fully covers a node stops there,
recording a pending tag that is pushed to the children only when
a later operation descends.  Operations arrive as rows of a
matrix: [1 l r v] adds v to x(l:r), [2 l r 0] asks the sum and
[3 l r 0] the minimum of x(l:r); answers come back in query
order and info.final is the array after every update.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def segtree(it, a):
        if len(a) != 2:
            raise EvalError(
                "segtree دو ورودی می‌خواهد: "
                "[answers, info] = segtree(x, ops)")
        if H["text_of"](a[0]) is not None \
                or H["text_of"](a[1]) is not None:
            raise EvalError("segtree: ورودی‌ها عددی‌اند")
        x = np.asarray(H["as_array"](a[0]), dtype=float)
        if np.iscomplexobj(x):
            if np.any(x.imag != 0):
                raise EvalError("segtree: x مختلط نیست")
            x = x.real
        if x.ndim != 2 or min(x.shape) != 1 or x.size == 0:
            raise EvalError("segtree: x بردار ناتهی است")
        x = x.ravel()
        if not np.all(np.isfinite(x)):
            raise EvalError("segtree: x متناهی است")
        ops = np.asarray(H["as_array"](a[1]), dtype=float)
        if np.iscomplexobj(ops):
            if np.any(ops.imag != 0):
                raise EvalError("segtree: ops مختلط نیست")
            ops = ops.real
        if ops.ndim != 2 or ops.shape[1] != 4 or ops.shape[0] == 0:
            raise EvalError(
                "segtree: ops ماتریس چهارستونی است؛ هر سطر "
                "[نوع l r v] با نوع ۱ افزودن، ۲ مجموع، ۳ کمینه")
        if not np.all(np.isfinite(ops)):
            raise EvalError("segtree: ops متناهی است")
        n = x.size
        if n > 200000 or ops.shape[0] > 200000:
            raise EvalError("segtree: ورودی بیش از اندازه است")
        for row in ops:
            kind, lo, hi = row[0], row[1], row[2]
            if kind not in (1.0, 2.0, 3.0):
                raise EvalError(
                    "segtree: نوع عملیات ۱ (افزودن)، ۲ (مجموع) یا "
                    "۳ (کمینه) است")
            if lo != int(lo) or hi != int(hi) \
                    or not 1 <= lo <= hi <= n:
                raise EvalError(
                    "segtree: بازهٔ [l r] درون ۱ تا طول x است")

        size = 4 * n + 4
        sums = [0.0] * size
        mins = [0.0] * size
        lazy = [0.0] * size

        def build(node, lo, hi):
            if lo == hi:
                sums[node] = mins[node] = float(x[lo - 1])
                return
            mid = (lo + hi) // 2
            build(node * 2, lo, mid)
            build(node * 2 + 1, mid + 1, hi)
            sums[node] = sums[node * 2] + sums[node * 2 + 1]
            mins[node] = min(mins[node * 2], mins[node * 2 + 1])

        def apply(node, lo, hi, v):
            sums[node] += v * (hi - lo + 1)
            mins[node] += v
            lazy[node] += v

        def push(node, lo, hi):
            if lazy[node] != 0.0 and lo != hi:
                mid = (lo + hi) // 2
                apply(node * 2, lo, mid, lazy[node])
                apply(node * 2 + 1, mid + 1, hi, lazy[node])
            lazy[node] = 0.0

        def update(node, lo, hi, ql, qr, v):
            if ql <= lo and hi <= qr:
                apply(node, lo, hi, v)
                return
            push(node, lo, hi)
            mid = (lo + hi) // 2
            if ql <= mid:
                update(node * 2, lo, mid, ql, qr, v)
            if qr > mid:
                update(node * 2 + 1, mid + 1, hi, ql, qr, v)
            sums[node] = sums[node * 2] + sums[node * 2 + 1]
            mins[node] = min(mins[node * 2], mins[node * 2 + 1])

        def query(node, lo, hi, ql, qr, want_min):
            if ql <= lo and hi <= qr:
                return mins[node] if want_min else sums[node]
            push(node, lo, hi)
            mid = (lo + hi) // 2
            parts = []
            if ql <= mid:
                parts.append(query(node * 2, lo, mid, ql, qr,
                                   want_min))
            if qr > mid:
                parts.append(query(node * 2 + 1, mid + 1, hi,
                                   ql, qr, want_min))
            return min(parts) if want_min else sum(parts)

        build(1, 1, n)
        answers = []
        kinds = []
        for row in ops:
            kind, lo, hi, v = int(row[0]), int(row[1]), \
                int(row[2]), float(row[3])
            if kind == 1:
                update(1, 1, n, lo, hi, v)
            else:
                answers.append(query(1, 1, n, lo, hi, kind == 3))
                kinds.append(float(kind))
        final = [query(1, 1, n, i, i, False)
                 for i in range(1, n + 1)]
        fields = ["final", "kinds", "nQueries", "n"]
        row = {
            "final": np.array([final], dtype=float),
            "kinds": np.array([kinds], dtype=float)
            if kinds else np.zeros((1, 0)),
            "nQueries": num(len(answers)),
            "n": num(n),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it,
            [np.array([answers], dtype=float)
             if answers else np.zeros((1, 0)), info])

    return {
        "segtree": (
            segtree,
            "[answers, info] = segtree(x, ops)\n"
            "درخت قطعه‌ای با انتشار تنبل: افزودن به بازه، مجموع "
            "بازه و کمینهٔ بازه، هر یک در زمان لگاریتمی؛ به‌روزرسانی "
            "پوشانندهٔ گره همان‌جا با برچسب تنبل می‌ایستد و فقط هنگام "
            "فرود بعدی به فرزندان رانده می‌شود. هر سطر ops به صورت "
            "[نوع l r v] است: نوع ۱ افزودن v به x(l:r)، نوع ۲ مجموع "
            "و نوع ۳ کمینه؛ پاسخ‌ها به ترتیب پرسش‌ها و آرایهٔ پایانی "
            "در info.final است.\n"
            "مثال: [answers, info] = segtree([1 2 3 4], "
            "[1 2 3 10; 2 1 4 0; 3 1 4 0])",
            (-1, 2), "دادهٔ بزرگ و سامانه"),
    }
