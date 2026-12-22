"""Phase 915: two-dimensional Fenwick tree (fenwick2d).

The 2-D binary indexed tree: cell (i, j) of the internal array
holds the sum of the lowbit(i) x lowbit(j) block ending at
(i, j), so a prefix rectangle sum walks O(log n log m) cells and
any rectangle follows by inclusion-exclusion over four prefixes.
Queries arrive as rows [r1 c1 r2 c2]; info.tree exposes the
internal array.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def fenwick2d(it, a):
        if len(a) != 2:
            raise EvalError(
                "fenwick2d دو ورودی می‌خواهد: "
                "[sums, info] = fenwick2d(A, rects)")
        if H["text_of"](a[0]) is not None \
                or H["text_of"](a[1]) is not None:
            raise EvalError("fenwick2d: ورودی‌ها عددی‌اند")
        A = np.asarray(H["as_array"](a[0]), dtype=float)
        if np.iscomplexobj(A):
            if np.any(A.imag != 0):
                raise EvalError("fenwick2d: A مختلط نیست")
            A = A.real
        if A.ndim != 2 or A.size == 0:
            raise EvalError("fenwick2d: A ماتریس ناتهی است")
        if not np.all(np.isfinite(A)):
            raise EvalError("fenwick2d: A متناهی است")
        rects = np.asarray(H["as_array"](a[1]), dtype=float)
        if np.iscomplexobj(rects):
            if np.any(rects.imag != 0):
                raise EvalError("fenwick2d: rects مختلط نیست")
            rects = rects.real
        if rects.ndim != 2 or rects.shape[1] != 4 \
                or rects.shape[0] == 0:
            raise EvalError(
                "fenwick2d: rects ماتریس چهارستونی است؛ هر سطر "
                "[r1 c1 r2 c2]")
        if not np.all(np.isfinite(rects)):
            raise EvalError("fenwick2d: rects متناهی است")
        rows, cols = A.shape
        if rows * cols > 1000000 or rects.shape[0] > 200000:
            raise EvalError("fenwick2d: ورودی بیش از اندازه است")
        for rect in rects:
            r1, c1, r2, c2 = rect
            if np.any(rect != np.floor(rect)) \
                    or not 1 <= r1 <= r2 <= rows \
                    or not 1 <= c1 <= c2 <= cols:
                raise EvalError(
                    "fenwick2d: هر مستطیل درون ابعاد A است و "
                    "r1<=r2 و c1<=c2")

        # Build: tree[i][j] = sum of the lowbit block ending at
        # (i, j), read off a plain 2-D prefix table of A.
        prefix = np.zeros((rows + 1, cols + 1))
        prefix[1:, 1:] = np.cumsum(np.cumsum(A, axis=0), axis=1)

        def block_sum(r1, c1, r2, c2):
            return (prefix[r2, c2] - prefix[r1 - 1, c2]
                    - prefix[r2, c1 - 1] + prefix[r1 - 1, c1 - 1])

        tree = [[0.0] * (cols + 1) for _ in range(rows + 1)]
        for i in range(1, rows + 1):
            for j in range(1, cols + 1):
                tree[i][j] = float(block_sum(
                    i - (i & -i) + 1, j - (j & -j) + 1, i, j))

        def prefix_sum(r, c):
            total = 0.0
            i = r
            while i > 0:
                j = c
                while j > 0:
                    total += tree[i][j]
                    j -= j & -j
                i -= i & -i
            return total

        sums = []
        for rect in rects:
            r1, c1, r2, c2 = (int(v) for v in rect)
            sums.append(prefix_sum(r2, c2)
                        - prefix_sum(r1 - 1, c2)
                        - prefix_sum(r2, c1 - 1)
                        + prefix_sum(r1 - 1, c1 - 1))
        fields = ["tree", "total", "rows", "cols"]
        row = {
            "tree": np.array([t[1:] for t in tree[1:]],
                             dtype=float),
            "total": num(prefix_sum(rows, cols)),
            "rows": num(rows),
            "cols": num(cols),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [np.array([sums], dtype=float), info])

    return {
        "fenwick2d": (
            fenwick2d,
            "[sums, info] = fenwick2d(A, rects)\n"
            "درخت فنویک دوبعدی: خانهٔ (i,j) آرایهٔ درونی مجموع بلوک "
            "lowbit(i) در lowbit(j) پایان‌یافته در همان خانه است، پس "
            "مجموع مستطیل پیشوندی با پیمودن خانه‌های لگاریتمی و "
            "مجموع هر مستطیل با شمول و عدم شمول چهار پیشوند به دست "
            "می‌آید. هر سطر rects به صورت [r1 c1 r2 c2] است و info "
            "آرایهٔ درونی و مجموع کل را دارد.\n"
            "مثال: [sums, info] = fenwick2d([1 2; 3 4], "
            "[1 1 2 2; 1 2 2 2; 2 1 2 1])",
            (-1, 2), "دادهٔ بزرگ و سامانه"),
    }
