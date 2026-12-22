"""Phase 578: normalize -- normalize data (MATLAB semantics+).

Methods: zscore (mean/std), robust (median/MAD), center, scale,
range/minmax to 'Range' [a b], maxabs, norm/l2, l1, iqr, mad and
softmax.  Operates along 'Dim' (1 columns by default, 2 rows),
omits NaN when computing statistics (NaN stays NaN), and maps a
constant slice to zeros instead of dividing by zero.  The center
and scale actually used are reported for reproducibility.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CAT = "آمار و احتمال"
    METHODS = ("zscore", "robust", "center", "scale", "range",
               "minmax", "maxabs", "norm", "l2", "l1", "iqr", "mad",
               "softmax")

    def num(x):
        return np.array([[float(x)]])

    def slice_params(v, method, rng):
        """(center, scale) for one 1-D slice, NaN omitted."""
        f = v[np.isfinite(v)]
        if f.size == 0:
            return 0.0, 1.0
        if method == "zscore":
            return f.mean(), (f.std(ddof=1) if f.size > 1 else 0.0)
        if method == "robust":
            med = np.median(f)
            return med, np.median(np.abs(f - med)) * 1.4826
        if method == "center":
            return f.mean(), 1.0
        if method == "scale":
            return 0.0, (f.std(ddof=1) if f.size > 1 else 0.0)
        if method in ("range", "minmax"):
            lo, hi = f.min(), f.max()
            # y = a + (x-lo)*(b-a)/(hi-lo): center/scale form below
            return lo, (hi - lo) / (rng[1] - rng[0]) \
                if hi > lo else 0.0
        if method == "maxabs":
            return 0.0, np.max(np.abs(f))
        if method in ("norm", "l2"):
            return 0.0, float(np.linalg.norm(f))
        if method == "l1":
            return 0.0, float(np.sum(np.abs(f)))
        if method == "iqr":
            return np.median(f), (np.percentile(f, 75)
                                  - np.percentile(f, 25))
        if method == "mad":
            med = np.median(f)
            return med, np.median(np.abs(f - med))
        return 0.0, 1.0                              # softmax

    def normalize(it, a):
        if not a:
            raise EvalError("normalize: [y, info] = normalize(x, "
                            "'zscore')")
        X = np.asarray(H["as_array"](a[0]), dtype=float)
        if np.iscomplexobj(X):
            raise EvalError("normalize: x حقیقی است")
        if X.ndim > 2 or X.size == 0:
            raise EvalError("normalize: x بردار یا ماتریس ناتهی است")
        rest = list(a[1:])
        method = "zscore"
        if rest and H["text_of"](rest[0]) is not None:
            t = H["text_of"](rest[0]).strip().lower()
            if t not in METHODS:
                raise EvalError("normalize: روش یکی از " +
                                " و ".join(METHODS) + " است")
            method = t
            rest = rest[1:]
        opts = H["name_value"]("normalize", rest, ["Dim", "Range"])
        dim = 1
        if "Dim" in opts:
            try:
                dim = float(H["scalar"](opts["Dim"]))
            except EvalError:
                raise EvalError("normalize: Dim یک یا دو است") from None
            if dim not in (1, 2):
                raise EvalError("normalize: Dim یک یا دو است")
            dim = int(dim)
        rng = (0.0, 1.0)
        if "Range" in opts:
            r = np.asarray(H["as_array"](opts["Range"]),
                           dtype=float).ravel()
            if r.size != 2 or not np.all(np.isfinite(r)) or \
                    r[1] <= r[0]:
                raise EvalError("normalize: Range بازهٔ [a b] با a<b است")
            rng = (float(r[0]), float(r[1]))
        was_row = X.ndim == 2 and X.shape[0] == 1 and X.shape[1] > 1
        M = X.reshape(-1, 1) if X.ndim == 1 else X
        if was_row and "Dim" not in opts:
            dim = 2
        work = M if dim == 1 else M.T
        Y = np.full(work.shape, np.nan)
        centers, scales = [], []
        for c in range(work.shape[1]):
            v = work[:, c]
            center, scale = slice_params(v, method, rng)
            centers.append(center)
            scales.append(scale)
            if method == "softmax":
                f = v[np.isfinite(v)]
                if f.size:
                    e = np.exp(v - f.max())
                    Y[:, c] = e / np.nansum(e)
                continue
            if scale == 0 or not math.isfinite(scale):
                Y[:, c] = np.where(np.isfinite(v), 0.0, np.nan)
                if method in ("range", "minmax"):
                    Y[:, c] = np.where(np.isfinite(v),
                                       (rng[0] + rng[1]) / 2, np.nan)
                continue
            Y[:, c] = (v - center) / scale
            if method in ("range", "minmax"):
                Y[:, c] = rng[0] + Y[:, c]
        out = Y if dim == 1 else Y.T
        if X.ndim == 1:
            out = out.reshape(X.shape)
        fields = ["method", "center", "scale", "dim"]
        row = {"method": method,
               "center": np.array([centers], dtype=float),
               "scale": np.array([scales], dtype=float),
               "dim": num(dim)}
        return H["multi_out"](it, [out, StructArray(fields, [[row]])])

    return {"normalize": (
        normalize,
        "[y, info] = normalize(x, 'zscore', 'Dim', 1)\n"
        "نرمال‌سازی داده: zscore (میانگین/انحراف معیار)، robust "
        "(میانه/MAD)، center و scale، range به بازهٔ 'Range'، maxabs، "
        "norm و l1، iqr، mad و softmax؛ در راستای Dim (پیش‌فرض ستون‌ها) "
        "و NaN در آمار نادیده گرفته و خودش NaN می‌ماند. برش ثابت صفر "
        "می‌شود و مرکز و مقیاس به‌کاررفته در info گزارش می‌شود.\n"
        "مثال: [y, info] = normalize([1;2;3], 'zscore')",
        (-1, 2), CAT)}
