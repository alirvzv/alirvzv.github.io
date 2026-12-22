"""Phase 577: rmmissing -- remove missing rows/elements and outliers.

MATLAB's rmmissing plus rmoutliers in one pass: rows (or columns, or
vector elements) with at least 'MinNumMissing' missing entries are
removed; with 'OutlierMethod' (median/MAD, quartiles/IQR, mean/std)
rows containing an outlier in any numeric column are removed too.
Tables keep their type and row times; the removed mask and counts
are reported.  Missing means NaN, <missing>, <undefined> or NaT.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    TableArray = H["TableArray"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]
    StructArray = H["StructArray"]
    CAT = "آمار و احتمال"
    OUTLIERS = ("none", "median", "quartiles", "mean")

    def num(x):
        return np.array([[float(x)]])

    def is_missing_scalar(v):
        if v is None:
            return True
        if isinstance(v, float) and math.isnan(v):
            return True
        if isinstance(v, np.ndarray):
            return v.size == 1 and bool(np.isnan(
                np.asarray(v, dtype=float)).all()) \
                if not np.iscomplexobj(v) else False
        if hasattr(v, "data"):
            return all(is_missing_scalar(x)
                       for row in v.data for x in row)
        return False

    def outlier_mask(col, method, factor):
        """Boolean mask over finite entries flagged as outliers."""
        x = np.asarray(col, dtype=float)
        finite = np.isfinite(x)
        mask = np.zeros(len(x), dtype=bool)
        if finite.sum() < 4:
            return mask
        v = x[finite]
        if method == "median":
            med = np.median(v)
            mad = np.median(np.abs(v - med)) * 1.4826
            if mad == 0:
                return mask
            mask = finite & (np.abs(x - med) > factor * mad)
        elif method == "quartiles":
            q1, q3 = np.percentile(v, [25, 75])
            iqr = q3 - q1
            if iqr == 0:
                return mask
            mask = finite & ((x < q1 - factor * iqr) |
                             (x > q3 + factor * iqr))
        else:                                        # mean
            mu, sd = v.mean(), v.std(ddof=1)
            if sd == 0:
                return mask
            mask = finite & (np.abs(x - mu) > factor * sd)
        return mask

    def rmmissing(it, a):
        if not a:
            raise EvalError("rmmissing: [y, removed, info] = "
                            "rmmissing(x, 'OutlierMethod', 'median')")
        opts = H["name_value"]("rmmissing", list(a[1:]),
                               ["MinNumMissing", "OutlierMethod",
                                "ThresholdFactor", "Dimension"])
        min_missing = 1
        if "MinNumMissing" in opts:
            try:
                min_missing = float(H["scalar"](opts["MinNumMissing"]))
            except EvalError:
                raise EvalError("rmmissing: MinNumMissing عدد صحیح "
                                "مثبت است") from None
            if min_missing < 1 or min_missing != int(min_missing):
                raise EvalError("rmmissing: MinNumMissing عدد صحیح "
                                "مثبت است")
            min_missing = int(min_missing)
        outlier = "none"
        if "OutlierMethod" in opts:
            t = H["text_of"](opts["OutlierMethod"])
            if t is None or t.strip().lower() not in OUTLIERS:
                raise EvalError("rmmissing: OutlierMethod یکی از " +
                                " و ".join(OUTLIERS) + " است")
            outlier = t.strip().lower()
        factor = {"median": 3.0, "quartiles": 1.5,
                  "mean": 3.0}.get(outlier, 3.0)
        if "ThresholdFactor" in opts:
            try:
                factor = float(H["scalar"](opts["ThresholdFactor"]))
            except EvalError:
                raise EvalError("rmmissing: ThresholdFactor عدد مثبت "
                                "است") from None
            if not math.isfinite(factor) or factor <= 0:
                raise EvalError("rmmissing: ThresholdFactor عدد مثبت "
                                "است")
        dim = 1
        if "Dimension" in opts:
            try:
                dim = float(H["scalar"](opts["Dimension"]))
            except EvalError:
                raise EvalError("rmmissing: Dimension یک یا دو است") \
                    from None
            if dim not in (1, 2):
                raise EvalError("rmmissing: Dimension یک یا دو است")
            dim = int(dim)
        x = a[0]
        if isinstance(x, TableArray):
            if dim == 2:
                raise EvalError("rmmissing: برای جدول فقط حذف سطر "
                                "(Dimension 1) است")
            n = x.height
            miss_count = np.zeros(n, dtype=int)
            out_mask = np.zeros(n, dtype=bool)
            for col in x.cols:
                if isinstance(col, np.ndarray):
                    c = np.asarray(col, dtype=float) \
                        if not np.iscomplexobj(col) else None
                    if c is not None:
                        miss_count += np.isnan(c).any(axis=1)
                        if outlier != "none":
                            for j in range(c.shape[1]):
                                out_mask |= outlier_mask(
                                    c[:, j], outlier, factor)
                elif hasattr(col, "data"):
                    for i in range(n):
                        if any(is_missing_scalar(v)
                               for v in col.data[i]):
                            miss_count[i] += 1
            removed = (miss_count >= min_missing) | out_mask
            keep = [i for i in range(n) if not removed[i]]
            cols = []
            for col in x.cols:
                if isinstance(col, np.ndarray):
                    cols.append(col[keep])
                elif hasattr(col, "_spawn"):
                    cols.append(col._spawn([list(col.data[i])
                                            for i in keep]))
                else:
                    cols.append(type(col)([list(col.data[i])
                                           for i in keep]))
            rowtimes = None
            if x.rowtimes is not None:
                rowtimes = x.rowtimes._spawn(
                    [list(x.rowtimes.data[i]) for i in keep])
            rownames = [x.rownames[i] for i in keep] \
                if x.rownames else None
            y = TableArray(x.names, cols, rownames, rowtimes,
                           x.time_name)
            return _out(it, y, removed, outlier, n)
        # numeric / string / cell vector or matrix
        if isinstance(x, (StringArray, CellArray)) or \
                hasattr(x, "cats"):
            if dim == 2:
                raise EvalError("rmmissing: Dimension 2 فقط ماتریس "
                                "عددی است")
            rows = x.data
            removed = np.array([
                sum(1 for v in row if is_missing_scalar(v))
                >= min_missing for row in rows], dtype=bool)
            keep = [i for i in range(len(rows)) if not removed[i]]
            y = x._spawn([list(rows[i]) for i in keep]) \
                if hasattr(x, "_spawn") else \
                type(x)([list(rows[i]) for i in keep])
            return _out(it, y, removed, outlier, len(rows))
        X = np.asarray(H["as_array"](x), dtype=float)
        if np.iscomplexobj(X):
            raise EvalError("rmmissing: x حقیقی است")
        if X.ndim > 2:
            raise EvalError("rmmissing: x بردار یا ماتریس است")
        was_row = X.ndim == 2 and X.shape[0] == 1 and X.shape[1] > 1
        if was_row and dim == 1 and "Dimension" not in opts:
            # row vector: remove elements, keep orientation
            removed = np.isnan(X.ravel())
            if outlier != "none":
                removed = removed | outlier_mask(X.ravel(), outlier,
                                                 factor)
            y = X[:, ~removed]
            return _out(it, y, removed, outlier, X.shape[1])
        if dim == 1:
            miss_count = np.isnan(X).sum(axis=1)
            removed = miss_count >= min_missing
            if outlier != "none":
                for j in range(X.shape[1]):
                    removed = removed | outlier_mask(X[:, j], outlier,
                                                     factor)
            y = X[~removed]
            return _out(it, y, removed, outlier, X.shape[0])
        miss_count = np.isnan(X).sum(axis=0)
        removed = miss_count >= min_missing
        y = X[:, ~removed]
        return _out(it, y, removed, outlier, X.shape[1])

    def _out(it, y, removed, outlier, total):
        fields = ["removedCount", "keptCount", "outlierMethod"]
        row = {"removedCount": num(int(removed.sum())),
               "keptCount": num(total - int(removed.sum())),
               "outlierMethod": outlier}
        mask = removed.reshape(-1, 1).astype(bool)
        return H["multi_out"](it, [y, mask,
                                   StructArray(fields, [[row]])])

    return {"rmmissing": (
        rmmissing,
        "[y, removed, info] = rmmmissing(x, 'OutlierMethod', 'median')\n"
        "حذف سطرهای (یا عنصرهای بردار و ستون‌های ماتریس با Dimension 2) "
        "دارای دست‌کم MinNumMissing مقدار گمشده (NaN و missing و NaT)؛ "
        "با OutlierMethod از median (MAD مقیاس‌شده) و quartiles (IQR) و "
        "mean (انحراف معیار) سطرهای پرت هم حذف می‌شوند و "
        "ThresholdFactor ضریب آستانه است. جدول نوع و زمان سطرش را نگه "
        "می‌دارد و removed ماسک حذف‌شده‌هاست.\n"
        "مثال: [y, removed] = rmmissing([1;2;NaN;100], "
        "'OutlierMethod', 'median')",
        (-1, 3), CAT)}
