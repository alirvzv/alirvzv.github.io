"""Phase 605: heatmapdata -- heatmap matrix, scaling, clustering.

Normalizes Z (none / row / col / global shares, or row/col z-scores),
derives percentile color limits and a diverging midpoint, and can
reorder rows/columns by average-linkage hierarchical clustering
(implemented here, deterministic, NaN-aware pairwise distances) so
similar rows and columns sit together.  Merge heights are reported.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "گرافیک و نمودار داده‌ای"
    OPTS = ["Normalize", "Cluster", "ColorPercentiles"]

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"heatmapdata: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"heatmapdata: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"heatmapdata: {what} ماتریس ناتهی است")
        return a

    def cluster_order(M):
        """Average-linkage agglomerative order of rows of M."""
        n = M.shape[0]
        if n == 1:
            return np.array([0]), np.zeros((0, 3))
        # Pairwise Euclidean distance over jointly finite entries.
        D = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                ok = np.isfinite(M[i]) & np.isfinite(M[j])
                if ok.sum() == 0:
                    d = 1e6
                else:
                    d = float(np.sqrt(np.mean((M[i, ok] - M[j, ok]) ** 2))
                              * np.sqrt(M.shape[1]))
                D[i, j] = D[j, i] = d
        clusters = [[i] for i in range(n)]
        merges = []
        while len(clusters) > 1:
            best = None
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    d = float(np.mean(D[np.ix_(clusters[i], clusters[j])]))
                    if best is None or d < best[0]:
                        best = (d, i, j)
            d, i, j = best
            merges.append([len(clusters[i]), len(clusters[j]), d])
            clusters[i] = clusters[i] + clusters[j]
            del clusters[j]
        return np.array(clusters[0]), np.array(merges)

    def heatmapdata(it, a):
        if len(a) < 1:
            raise EvalError("heatmapdata: [Zout, info] = heatmapdata(Z)")
        Z = mat(a[0], "Z")
        if max(Z.shape) > 500:
            raise EvalError("heatmapdata: هر بُعد حداکثر 500 است")
        opts = H["name_value"]("heatmapdata", list(a[1:]), OPTS)
        mode = H["text_of"](opts["Normalize"]).strip().lower() \
            if "Normalize" in opts and H["text_of"](opts["Normalize"]) \
            else "none"
        if mode not in ("none", "row", "col", "global",
                        "zscore-row", "zscore-col"):
            raise EvalError("heatmapdata: Normalize یکی از 'none' و 'row' "
                            "و 'col' و 'global' و 'zscore-row' و "
                            "'zscore-col' است")
        cluster = bool(H["scalar"](opts["Cluster"])) \
            if "Cluster" in opts else False
        if cluster and max(Z.shape) > 200:
            raise EvalError("heatmapdata: خوشه‌بندی حداکثر 200 سطر/ستون")

        finite = np.isfinite(Z)
        if finite.sum() == 0:
            raise EvalError("heatmapdata: هیچ دادهٔ متناهی نیست")
        Zn = Z.copy()
        if mode == "row":
            s = np.nansum(np.where(finite, Z, 0), axis=1, keepdims=True)
            Zn = np.where(s != 0, Z / np.where(s == 0, 1, s), np.nan)
        elif mode == "col":
            s = np.nansum(np.where(finite, Z, 0), axis=0, keepdims=True)
            Zn = np.where(s != 0, Z / np.where(s == 0, 1, s), np.nan)
        elif mode == "global":
            total = np.nansum(Z)
            if total == 0:
                raise EvalError("heatmapdata: مجموع داده صفر است")
            Zn = Z / total
        elif mode == "zscore-row":
            mu = np.nanmean(Z, axis=1, keepdims=True)
            sd = np.nanstd(Z, axis=1, keepdims=True)
            Zn = np.where(sd > 0, (Z - mu) / np.where(sd == 0, 1, sd), 0.0)
            Zn[~finite] = np.nan
        elif mode == "zscore-col":
            mu = np.nanmean(Z, axis=0, keepdims=True)
            sd = np.nanstd(Z, axis=0, keepdims=True)
            Zn = np.where(sd > 0, (Z - mu) / np.where(sd == 0, 1, sd), 0.0)
            Zn[~finite] = np.nan

        pct = mat(opts["ColorPercentiles"], "ColorPercentiles").ravel() \
            if "ColorPercentiles" in opts else np.array([2.0, 98.0])
        if pct.size != 2 or not (0 <= pct[0] < pct[1] <= 100):
            raise EvalError("heatmapdata: ColorPercentiles برابر "
                            "[lo hi] با 0<=lo<hi<=100 است")
        vals = Zn[np.isfinite(Zn)]
        clo, chi = np.percentile(vals, pct)
        if clo == chi:
            clo, chi = float(vals.min()), float(vals.max())
        midpoint = 0.0 if clo < 0 < chi else float(np.median(vals))

        if cluster:
            row_order, row_merges = cluster_order(Zn)
            col_order, col_merges = cluster_order(Zn.T)
        else:
            row_order = np.arange(Z.shape[0])
            col_order = np.arange(Z.shape[1])
            row_merges = np.zeros((0, 3))
            col_merges = np.zeros((0, 3))
        Zout = Zn[np.ix_(row_order, col_order)]

        num = lambda v: np.array([[float(v)]])
        fields = ["normalize", "rowOrder", "colOrder", "rowMeans",
                  "colMeans", "colorLim", "midpoint", "nMissing",
                  "rowMerges", "colMerges", "valueMin", "valueMax"]
        with np.errstate(all="ignore"):
            row_means = np.nanmean(Zn, axis=1)
            col_means = np.nanmean(Zn, axis=0)
        info = H["StructArray"](fields, [[{
            "normalize": mode,
            "rowOrder": (row_order + 1).reshape(1, -1).astype(float),
            "colOrder": (col_order + 1).reshape(1, -1).astype(float),
            "rowMeans": row_means.reshape(1, -1),
            "colMeans": col_means.reshape(1, -1),
            "colorLim": np.array([[clo, chi]]),
            "midpoint": num(midpoint),
            "nMissing": num((~finite).sum()),
            "rowMerges": row_merges,
            "colMerges": col_merges,
            "valueMin": num(vals.min()),
            "valueMax": num(vals.max()),
        }]])
        return H["multi_out"](it, [Zout, info])

    return {"heatmapdata": (
        heatmapdata,
        "[Zout, info] = heatmapdata(Z, 'Normalize', 'row', 'Cluster', 1)\n"
        "دادهٔ نقشهٔ حرارتی: نرمال‌سازی سطری/ستونی/سراسری یا z-score، "
        "حد رنگ از صدک‌ها و نقطهٔ میانی واگرا، و با Cluster=1 مرتب‌سازی "
        "سطرها و ستون‌ها با خوشه‌بندی سلسله‌مراتبی میانگین‌پیوند تا "
        "مشابه‌ها کنار هم بنشینند؛ ترتیب و ارتفاع ادغام‌ها در info است.\n"
        "مثال: [Zout, info] = heatmapdata([1 2; 3 4; 1.1 2.1], "
        "'Cluster', 1)",
        (-1, 2), CAT)}
