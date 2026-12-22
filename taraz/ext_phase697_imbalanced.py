"""Phase 697: imbalanced -- resampling for imbalanced classes.

[X2, y2, info] = imbalanced(X, y, 'Method', m, 'Ratio', r, ...
    'Neighbors', k, 'Seed', s)
Methods: 'smote' (synthetic minority points interpolated toward a
random one of the k nearest same-class neighbours), 'oversample'
(random duplication), 'undersample' (random majority removal) and
'weights' (no resampling; info.weights holds balanced class weights
n/(classes*count)).  Ratio is the target minority/majority ratio in
(0,1], default 1 (full balance); every class below the target count
is raised (or, for undersample, every class above it is cut).
info carries counts before/after per class.  Deterministic for a
fixed Seed.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def imbalanced(it, a):
        if len(a) < 2:
            raise EvalError("imbalanced دو ورودی می‌خواهد: "
                            "[X2, y2] = imbalanced(X, y)")
        X = np.asarray(H["as_array"](a[0]), dtype=float)
        y = np.asarray(H["as_array"](a[1]), dtype=float).ravel()
        if X.ndim != 2 or X.shape[0] != y.size or y.size == 0 \
                or not np.all(np.isfinite(X)) \
                or not np.all(np.isfinite(y)):
            raise EvalError("imbalanced: X ماتریس n×p و y بردار "
                            "nتایی متناهی است")
        opts = H["name_value"]("imbalanced", a[2:], [
            "Method", "Ratio", "Neighbors", "Seed"])
        method = H["text_of"](opts["Method"]).lower() \
            if "Method" in opts else "smote"
        if method not in ("smote", "oversample", "undersample",
                          "weights"):
            raise EvalError("imbalanced: Method یکی از smote و "
                            "oversample و undersample و weights است")
        ratio = float(H["scalar"](opts["Ratio"])) if "Ratio" in opts \
            else 1.0
        if not 0 < ratio <= 1:
            raise EvalError("imbalanced: Ratio در (0,1] است")
        neighbors = int(float(H["scalar"](opts["Neighbors"]))) \
            if "Neighbors" in opts else 5
        seed = int(float(H["scalar"](opts["Seed"]))) \
            if "Seed" in opts else 0
        if neighbors < 1 or seed < 0:
            raise EvalError("imbalanced: Neighbors مثبت و Seed "
                            "نامنفی است")

        classes, counts = np.unique(y, return_counts=True)
        if len(classes) < 2:
            raise EvalError("imbalanced: دست‌کم دو کلاس لازم است")
        rng = np.random.default_rng(seed)
        weights = len(y) / (len(classes) * counts.astype(float))
        X2, y2 = X, y
        if method == "undersample":
            target = max(1, int(round(counts.min() / ratio)))
            keep = []
            for c in classes:
                idx = np.where(y == c)[0]
                if len(idx) > target:
                    idx = rng.choice(idx, size=target, replace=False)
                keep.append(idx)
            keep = np.sort(np.concatenate(keep))
            X2, y2 = X[keep], y[keep]
        elif method in ("smote", "oversample"):
            target = int(round(counts.max() * ratio))
            extra_x, extra_y = [], []
            for c, cnt in zip(classes, counts):
                need = target - cnt
                if need <= 0:
                    continue
                idx = np.where(y == c)[0]
                Xc = X[idx]
                if method == "oversample" or len(idx) == 1:
                    pick = rng.integers(len(idx), size=need)
                    extra_x.append(Xc[pick])
                else:
                    k = min(neighbors, len(idx) - 1)
                    d2 = ((Xc[:, None, :] - Xc[None, :, :]) ** 2).sum(2)
                    np.fill_diagonal(d2, np.inf)
                    nn = np.argsort(d2, axis=1)[:, :k]
                    base = rng.integers(len(idx), size=need)
                    mate = nn[base, rng.integers(k, size=need)]
                    lam = rng.random((need, 1))
                    extra_x.append(Xc[base] + lam * (Xc[mate]
                                                     - Xc[base]))
                extra_y.append(np.full(need, c))
            if extra_x:
                X2 = np.vstack([X] + extra_x)
                y2 = np.concatenate([y] + extra_y)
        _, counts_after = np.unique(y2, return_counts=True)
        fields = ["classes", "countsBefore", "countsAfter", "weights",
                  "method", "seed"]
        row = {"classes": classes.reshape(1, -1),
               "countsBefore": counts.reshape(1, -1).astype(float),
               "countsAfter": counts_after.reshape(1, -1)
               .astype(float),
               "weights": weights.reshape(1, -1),
               "method": method, "seed": num(seed)}
        info = StructArray(fields, [[row]])
        return multi_out(it, [X2, y2.reshape(-1, 1), info])

    return {"imbalanced": (
        imbalanced,
        "[X2, y2, info] = imbalanced(X, y, 'Method', 'smote')\n"
        "بازنمونه‌گیری دادهٔ نامتوازن: SMOTE نقطهٔ ساختگی اقلیت را روی "
        "پاره‌خط میان نمونه و یکی از k همسایهٔ هم‌کلاس می‌سازد؛ "
        "'oversample' تکثیر تصادفی، 'undersample' حذف تصادفی اکثریت و "
        "'weights' بی‌بازنمونه‌گیری وزن متوازن هر کلاس را در info "
        "می‌دهد. 'Ratio' نسبت هدف اقلیت به اکثریت در (0,1] است. "
        "info شمار هر کلاس پیش و پس را دارد. بذر ثابت، نتیجهٔ قطعی "
        "می‌دهد.\n"
        "مثال: X = [randn(30,2); randn(6,2)+3]; y = [ones(30,1); "
        "2*ones(6,1)]; [X2, y2] = imbalanced(X, y, 'Seed', 1)",
        (-1, 3), "یادگیری ماشین")}
