"""Phase 603: boxplot -- box-and-whisker statistics per group.

Columns of X are groups (a vector is one group).  Quartiles use the
type-7 linear-interpolation definition (MATLAB prctile / numpy
default), whiskers reach the farthest points inside the
Whisker*IQR fences, points beyond are outliers, and notches are
median +/- 1.58*IQR/sqrt(n).  Non-finite values are dropped per
group and counted.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "گرافیک و نمودار داده‌ای"
    OPTS = ["Whisker", "Group"]

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"boxplot: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"boxplot: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"boxplot: {what} ماتریس ناتهی است")
        return a

    def boxplot(it, a):
        if len(a) < 1:
            raise EvalError("boxplot: [stats, info] = boxplot(X)")
        X = mat(a[0], "X")
        opts = H["name_value"]("boxplot", list(a[1:]), OPTS)
        whisk = float(H["scalar"](opts["Whisker"])) \
            if "Whisker" in opts else 1.5
        if whisk <= 0:
            raise EvalError("boxplot: Whisker مثبت است")
        if "Group" in opts:
            g = mat(opts["Group"], "Group").ravel()
            vals = X.ravel()
            if g.size != vals.size:
                raise EvalError("boxplot: Group هم‌طول داده است")
            labels = np.unique(g[np.isfinite(g)])
            if labels.size == 0 or labels.size > 200:
                raise EvalError("boxplot: شمار گروه‌ها میان 1 و 200 است")
            groups = [vals[g == lab] for lab in labels]
        else:
            if min(X.shape) == 1:
                groups = [X.ravel()]
                labels = np.array([1.0])
            else:
                if X.shape[1] > 200:
                    raise EvalError("boxplot: حداکثر 200 گروه (ستون)")
                groups = [X[:, j] for j in range(X.shape[1])]
                labels = np.arange(1, X.shape[1] + 1, dtype=float)

        rows = []
        outlier_cells = []
        for lab, gv in zip(labels, groups):
            v = gv[np.isfinite(gv)]
            if v.size == 0:
                raise EvalError("boxplot: گروهی بدون دادهٔ متناهی است")
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            iqr = q3 - q1
            lo_fence, hi_fence = q1 - whisk * iqr, q3 + whisk * iqr
            inside = v[(v >= lo_fence) & (v <= hi_fence)]
            out = np.sort(v[(v < lo_fence) | (v > hi_fence)])
            notch = 1.58 * iqr / np.sqrt(v.size)
            rows.append([
                lab, v.size, v.min(), q1, med, q3, v.max(),
                inside.min(), inside.max(), iqr, v.mean(),
                v.std(ddof=1) if v.size > 1 else 0.0,
                med - notch, med + notch, out.size,
                gv.size - v.size])
            outlier_cells.append(out.reshape(1, -1))
        stats = np.array(rows, dtype=float)
        num = lambda v: np.array([[float(v)]])
        fields = ["columns", "groups", "whisker", "outliers",
                  "totalOutliers", "overallMedian"]
        allv = np.concatenate([g[np.isfinite(g)] for g in groups])
        info = H["StructArray"](fields, [[{
            "columns": H["CellArray"]([[
                "group", "n", "min", "q1", "median", "q3", "max",
                "lowerWhisker", "upperWhisker", "iqr", "mean", "std",
                "notchLo", "notchHi", "outlierCount", "nDropped"]]),
            "groups": labels.reshape(1, -1),
            "whisker": num(whisk),
            "outliers": H["CellArray"]([outlier_cells]),
            "totalOutliers": num(stats[:, 14].sum()),
            "overallMedian": num(np.median(allv)),
        }]])
        return H["multi_out"](it, [stats, info])

    return {"boxplot": (
        boxplot,
        "[stats, info] = boxplot(X, 'Whisker', 1.5)\n"
        "آمار نمودار جعبه‌ای هر گروه (ستون‌های X یا گروه‌بندی با "
        "'Group'): سطرهای stats برابر [group n min q1 median q3 max "
        "lowerWhisker upperWhisker iqr mean std notchLo notchHi "
        "outlierCount nDropped] و info نقاط پرت هر گروه را در سلول "
        "outliers می‌دهد. چارک‌ها تعریف نوع ۷ (درون‌یابی خطی) دارند.\n"
        "مثال: [stats, info] = boxplot([1:10 100]')",
        (-1, 2), CAT)}
