"""Phase 579: discretize2 -- multi-method binning.

discretize (phase 194) takes explicit edges or a uniform bin count.
discretize2 chooses edges by method: uniform, quantile (equal
frequency), fd (Freedman-Diaconis), scott, sturges, sqrt, and
jenks/kmeans -- the exact 1-D k-means optimum by dynamic programming
over sorted unique values (minimizes within-bin sum of squares).
Returns bins, edges and a report with counts and within-SS.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    CAT = "آمار و احتمال"
    METHODS = ("uniform", "quantile", "fd", "scott", "sturges",
               "sqrt", "jenks", "kmeans")

    def num(x):
        return np.array([[float(x)]])

    def jenks_edges(v, k):
        """Exact 1-D k-means (Jenks) edges via DP on unique values."""
        uniq, counts = np.unique(v, return_counts=True)
        m = len(uniq)
        if k >= m:
            # each value its own bin: edges between values
            edges = [uniq[0]]
            edges += [(uniq[i] + uniq[i + 1]) / 2
                      for i in range(m - 1)]
            edges.append(uniq[-1])
            return np.array(edges, dtype=float)
        if m > 600:
            raise EvalError("discretize2: jenks حداکثر 600 مقدار یکتا "
                            "می‌پذیرد؛ روش دیگری برگزینید")
        w = counts.astype(float)
        # prefix sums for segment cost
        cw = np.concatenate([[0], np.cumsum(w)])
        cs = np.concatenate([[0], np.cumsum(w * uniq)])
        cs2 = np.concatenate([[0], np.cumsum(w * uniq ** 2)])

        def cost(i, j):          # uniq[i:j] in one bin
            W = cw[j] - cw[i]
            S = cs[j] - cs[i]
            return (cs2[j] - cs2[i]) - S * S / W

        INF = float("inf")
        dp = np.full((k + 1, m + 1), INF)
        cut = np.zeros((k + 1, m + 1), dtype=int)
        dp[0, 0] = 0.0
        for bins in range(1, k + 1):
            for j in range(bins, m + 1):
                best, arg = INF, bins - 1
                for i in range(bins - 1, j):
                    val = dp[bins - 1, i] + cost(i, j)
                    if val < best:
                        best, arg = val, i
                dp[bins, j], cut[bins, j] = best, arg
        bounds = []
        j = m
        for bins in range(k, 0, -1):
            i = cut[bins, j]
            bounds.append(i)
            j = i
        bounds = sorted(bounds)
        edges = [uniq[0]]
        for i in bounds[1:]:
            edges.append((uniq[i - 1] + uniq[i]) / 2)
        edges.append(uniq[-1])
        return np.array(edges, dtype=float)

    def discretize2(it, a):
        if not a:
            raise EvalError("discretize2: [bins, edges, info] = "
                            "discretize2(x, 'quantile', 4)")
        X = np.asarray(H["as_array"](a[0]), dtype=float)
        if np.iscomplexobj(X):
            raise EvalError("discretize2: x حقیقی است")
        if X.ndim > 2:
            raise EvalError("discretize2: x بردار یا ماتریس است")
        rest = list(a[1:])
        method = "uniform"
        nbins = None
        if rest and H["text_of"](rest[0]) is not None:
            t = H["text_of"](rest[0]).strip().lower()
            if t not in METHODS:
                raise EvalError("discretize2: روش یکی از " +
                                " و ".join(METHODS) + " است")
            method = t
            rest = rest[1:]
        if rest and H["text_of"](rest[0]) is None:
            try:
                nbins = float(H["scalar"](rest[0]))
            except EvalError:
                raise EvalError("discretize2: شمار بازه عدد صحیح مثبت "
                                "است") from None
            if nbins < 1 or nbins != int(nbins) or nbins > 1000:
                raise EvalError("discretize2: شمار بازه میان 1 و 1000 "
                                "است")
            nbins = int(nbins)
            rest = rest[1:]
        opts = H["name_value"]("discretize2", rest, ["IncludedEdge"])
        incl = "left"
        if "IncludedEdge" in opts:
            t = H["text_of"](opts["IncludedEdge"])
            if t is None or t.strip().lower() not in ("left", "right"):
                raise EvalError("discretize2: IncludedEdge یکی از "
                                "'left' و 'right' است")
            incl = t.strip().lower()
        finite = X[np.isfinite(X)]
        if finite.size == 0:
            raise EvalError("discretize2: x هیچ مقدار متناهی ندارد")
        lo, hi = float(finite.min()), float(finite.max())
        n = finite.size
        if method in ("fd", "scott", "sturges", "sqrt") and \
                nbins is not None:
            raise EvalError("discretize2: روش خودکار شمار بازه "
                            "نمی‌گیرد")
        if nbins is None and method in ("uniform", "quantile",
                                        "jenks", "kmeans"):
            nbins = 10
        if lo == hi:
            edges = np.array([lo - 0.5, hi + 0.5])
        elif method == "uniform":
            edges = np.linspace(lo, hi, nbins + 1)
        elif method == "quantile":
            qs = np.linspace(0, 100, nbins + 1)
            edges = np.percentile(finite, qs)
            edges = np.unique(edges)
            if len(edges) < 2:
                edges = np.array([lo, hi])
            edges[0], edges[-1] = lo, hi
        elif method in ("jenks", "kmeans"):
            edges = jenks_edges(finite, nbins)
        else:
            if method == "sturges":
                k = int(math.ceil(math.log2(n))) + 1
            elif method == "sqrt":
                k = int(math.ceil(math.sqrt(n)))
            elif method == "scott":
                sd = finite.std(ddof=1) if n > 1 else 0.0
                width = 3.5 * sd / n ** (1 / 3) if sd > 0 else 0.0
                k = int(math.ceil((hi - lo) / width)) if width > 0 \
                    else 1
            else:                                    # fd
                iqr = np.percentile(finite, 75) - \
                    np.percentile(finite, 25)
                width = 2 * iqr / n ** (1 / 3) if iqr > 0 else 0.0
                k = int(math.ceil((hi - lo) / width)) if width > 0 \
                    else int(math.ceil(math.sqrt(n)))
            k = max(1, min(k, 1000))
            edges = np.linspace(lo, hi, k + 1)
        k = len(edges) - 1
        bins = np.full(X.shape, np.nan)
        flat_x, flat_b = X.ravel(), bins.ravel()
        for i, v in enumerate(flat_x):
            if not math.isfinite(v):
                continue
            if incl == "left":
                if edges[0] <= v < edges[-1]:
                    flat_b[i] = np.searchsorted(edges, v, side="right")
                elif v == edges[-1]:
                    flat_b[i] = k
            else:
                if edges[0] < v <= edges[-1]:
                    flat_b[i] = np.searchsorted(edges, v, side="left")
                elif v == edges[0]:
                    flat_b[i] = 1
        counts = np.array([[float(np.sum(flat_b == j + 1))]
                           for j in range(k)]).T
        within = 0.0
        for j in range(k):
            seg = finite[(np.searchsorted(edges, finite,
                                           side="right") - 1 == j) |
                         ((finite == edges[-1]) & (j == k - 1))]
            if seg.size:
                within += float(np.sum((seg - seg.mean()) ** 2))
        fields = ["method", "binCount", "counts", "centers",
                  "withinSS", "totalSS"]
        row = {"method": method, "binCount": num(k), "counts": counts,
               "centers": ((edges[:-1] + edges[1:]) / 2).reshape(1, -1),
               "withinSS": num(within),
               "totalSS": num(float(np.sum((finite - finite.mean())
                                           ** 2)))}
        return H["multi_out"](it, [bins, edges.reshape(1, -1),
                                   StructArray(fields, [[row]])])

    return {"discretize2": (
        discretize2,
        "[bins, edges, info] = discretize2(x, 'quantile', 4)\n"
        "گسسته‌سازی چندروش: uniform هم‌پهنا، quantile هم‌فراوانی، "
        "fd و scott و sturges و sqrt با شمار بازهٔ خودکار، و jenks "
        "(kmeans یک‌بعدی دقیق با برنامه‌ریزی پویا، کمینهٔ مجموع مربع‌های "
        "درون‌بازه). bins هم‌شکل x است و NaN و بیرون‌از‌بازه NaN "
        "می‌گیرد؛ info شمار هر بازه و withinSS را گزارش می‌کند.\n"
        "مثال: [bins, edges, info] = discretize2([1 2 3 100], "
        "'jenks', 2)",
        (-1, 3), CAT)}
