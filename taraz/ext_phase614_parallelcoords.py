"""Phase 614: parallelcoords -- parallel-coordinates scaling data.

Scales each column of X (min-max, z-score, robust median/IQR, or
none), returns per-axis limits and nice ticks, adjacent-axis
correlations (the crossing structure a reader sees), polyline
lengths in scaled space, and per-group scaled means when a Group
vector is given.  A suggested axis order that maximises adjacent
|correlation| is found by greedy insertion.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "گرافیک و نمودار داده‌ای"
    OPTS = ["Normalize", "Group"]

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"parallelcoords: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"parallelcoords: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"parallelcoords: {what} ماتریس ناتهی است")
        return a

    def nice_ticks(lo, hi, target=6):
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        raw = (hi - lo) / max(target - 1, 1)
        mag = 10.0 ** np.floor(np.log10(raw))
        step = min((1, 2, 2.5, 5, 10),
                   key=lambda c: abs(c * mag - raw)) * mag
        return np.arange(np.floor(lo / step) * step,
                         np.ceil(hi / step) * step + 0.5 * step, step)

    def parallelcoords(it, a):
        if len(a) < 1:
            raise EvalError("parallelcoords: [scaled, info] = "
                            "parallelcoords(X)")
        X = mat(a[0], "X")
        opts = H["name_value"]("parallelcoords", list(a[1:]), OPTS)
        if X.shape[1] < 2 or X.shape[1] > 100 or X.shape[0] > 100000:
            raise EvalError("parallelcoords: X دست‌کم دو ستون و حداکثر "
                            "100 ستون دارد")
        if not np.all(np.isfinite(X)):
            raise EvalError("parallelcoords: X باید سراسر متناهی باشد")
        mode = H["text_of"](opts["Normalize"]).strip().lower() \
            if "Normalize" in opts and H["text_of"](opts["Normalize"]) \
            else "minmax"
        if mode not in ("minmax", "zscore", "robust", "none"):
            raise EvalError("parallelcoords: Normalize یکی از 'minmax' و "
                            "'zscore' و 'robust' و 'none' است")
        n, p = X.shape
        centre = np.zeros(p)
        spread = np.ones(p)
        if mode == "minmax":
            centre, spread = X.min(axis=0), X.max(axis=0) - X.min(axis=0)
        elif mode == "zscore":
            centre, spread = X.mean(axis=0), X.std(axis=0, ddof=1) \
                if n > 1 else np.ones(p)
        elif mode == "robust":
            centre = np.median(X, axis=0)
            spread = np.percentile(X, 75, axis=0) \
                - np.percentile(X, 25, axis=0)
        spread = np.where(spread == 0, 1.0, spread)
        scaled = (X - centre) / spread
        if mode == "minmax":
            scaled[:, X.max(axis=0) == X.min(axis=0)] = 0.5

        ticks = [nice_ticks(float(X[:, j].min()), float(X[:, j].max()))
                 .reshape(1, -1) for j in range(p)]
        corr = np.corrcoef(X, rowvar=False) if n > 1 else np.eye(p)
        corr = np.nan_to_num(corr)
        adjacent = np.array([corr[j, j + 1] for j in range(p - 1)])
        lengths = np.sum(np.hypot(1.0, np.diff(scaled, axis=1)), axis=1)

        # Greedy axis order maximising adjacent |corr|.
        remaining = list(range(p))
        order = [remaining.pop(int(np.argmax(
            np.sum(np.abs(corr), axis=1))))]
        while remaining:
            nxt = max(remaining, key=lambda j: abs(corr[order[-1], j]))
            order.append(nxt)
            remaining.remove(nxt)
        order_score = float(np.sum([abs(corr[order[j], order[j + 1]])
                                    for j in range(p - 1)]))
        base_score = float(np.sum(np.abs(adjacent)))

        group_means = np.zeros((0, p))
        group_labels = np.zeros((1, 0))
        if "Group" in opts:
            g = mat(opts["Group"], "Group").ravel()
            if g.size != n:
                raise EvalError("parallelcoords: Group هم‌طول سطرهای X است")
            labels = np.unique(g)
            group_labels = labels.reshape(1, -1)
            group_means = np.array([scaled[g == lab].mean(axis=0)
                                    for lab in labels])
        num = lambda v: np.array([[float(v)]])
        fields = ["normalize", "axisMin", "axisMax", "axisTicks",
                  "centre", "spread", "adjacentCorr", "corrMatrix",
                  "lineLengths", "suggestedOrder", "orderScore",
                  "baseScore", "groupLabels", "groupMeans"]
        info = H["StructArray"](fields, [[{
            "normalize": mode,
            "axisMin": X.min(axis=0).reshape(1, -1),
            "axisMax": X.max(axis=0).reshape(1, -1),
            "axisTicks": H["CellArray"]([ticks]),
            "centre": centre.reshape(1, -1),
            "spread": spread.reshape(1, -1),
            "adjacentCorr": adjacent.reshape(1, -1),
            "corrMatrix": corr,
            "lineLengths": lengths.reshape(-1, 1),
            "suggestedOrder": (np.array(order) + 1).reshape(1, -1)
            .astype(float),
            "orderScore": num(order_score),
            "baseScore": num(base_score),
            "groupLabels": group_labels,
            "groupMeans": group_means,
        }]])
        return H["multi_out"](it, [scaled, info])

    return {"parallelcoords": (
        parallelcoords,
        "[scaled, info] = parallelcoords(X, 'Normalize', 'minmax')\n"
        "دادهٔ مختصات موازی: مقیاس هر محور (minmax یا zscore یا robust "
        "میانه/IQR)، حد و تیک هر محور، همبستگی محورهای مجاور و ماتریس "
        "همبستگی، طول چندخطی هر مشاهده و ترتیب پیشنهادی محورها برای "
        "بیشینه‌کردن همبستگی مجاور؛ با Group میانگین مقیاس‌شدهٔ هر "
        "گروه هم می‌آید.\n"
        "مثال: [scaled, info] = parallelcoords([1 10 5; 2 8 7; 3 6 9])",
        (-1, 2), CAT)}
