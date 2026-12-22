"""Phase 698: anomaly2 -- isolation forest / LOF anomaly scores.

[score, info] = anomaly2(X, 'Method', 'iforest'|'lof', ...
    'Trees', t, 'Subsample', psi, 'Neighbors', k, ...
    'Contamination', q, 'Seed', s)
Isolation forest: each tree recursively splits a random subsample
on a random feature at a uniform threshold; the score is
2^(-E[h(x)]/c(psi)) with the standard c(psi) = 2*H(psi-1) -
2*(psi-1)/psi normalisation, so anomalies near 1 isolate in few
splits.  LOF instead compares each point's local reachability
density with its k neighbours' (score ~1 for inliers, >>1 for
outliers).  info.isAnomaly flags the top Contamination fraction by
score and info.threshold is the cut.  Deterministic for a fixed
Seed.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def anomaly2(it, a):
        if not a:
            raise EvalError("anomaly2 ماتریس می‌خواهد: "
                            "[s, info] = anomaly2(X)")
        X = np.asarray(H["as_array"](a[0]), dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2 or X.shape[0] < 4 \
                or not np.all(np.isfinite(X)):
            raise EvalError("anomaly2: X ماتریس متناهی با دست‌کم 4 "
                            "سطر است")
        n, p = X.shape
        opts = H["name_value"]("anomaly2", a[1:], [
            "Method", "Trees", "Subsample", "Neighbors",
            "Contamination", "Seed"])
        method = H["text_of"](opts["Method"]).lower() \
            if "Method" in opts else "iforest"
        if method not in ("iforest", "lof"):
            raise EvalError("anomaly2: Method یا iforest یا lof است")
        trees = int(float(H["scalar"](opts["Trees"]))) \
            if "Trees" in opts else 100
        psi = int(float(H["scalar"](opts["Subsample"]))) \
            if "Subsample" in opts else min(256, n)
        neighbors = int(float(H["scalar"](opts["Neighbors"]))) \
            if "Neighbors" in opts else 10
        contamination = float(H["scalar"](opts["Contamination"])) \
            if "Contamination" in opts else 0.05
        seed = int(float(H["scalar"](opts["Seed"]))) \
            if "Seed" in opts else 0
        if not 1 <= trees <= 2000 or not 2 <= psi <= n \
                or not 1 <= neighbors < n \
                or not 0 < contamination <= 0.5 or seed < 0:
            raise EvalError("anomaly2: گزینه‌ای بیرون دامنه است")

        rng = np.random.default_rng(seed)
        if method == "iforest":
            def c_factor(m):
                if m <= 1:
                    return 0.0
                harmonic = math.log(m - 1) + 0.5772156649
                return 2 * harmonic - 2 * (m - 1) / m

            height_limit = int(math.ceil(math.log2(max(psi, 2))))
            path_sum = np.zeros(n)

            def build(idx, depth):
                if len(idx) <= 1 or depth >= height_limit:
                    return ("leaf", len(idx))
                for _ in range(10):
                    j = int(rng.integers(p))
                    lo, hi = X[idx, j].min(), X[idx, j].max()
                    if hi > lo:
                        break
                else:
                    return ("leaf", len(idx))
                th = rng.uniform(lo, hi)
                left = idx[X[idx, j] < th]
                right = idx[X[idx, j] >= th]
                if len(left) == 0 or len(right) == 0:
                    return ("leaf", len(idx))
                return (j, th, build(left, depth + 1),
                        build(right, depth + 1))

            def path_length(node, x, depth):
                if node[0] == "leaf":
                    return depth + c_factor(node[1])
                j, th, left, right = node
                return path_length(left if x[j] < th else right, x,
                                   depth + 1)

            for _ in range(trees):
                idx = rng.choice(n, size=psi, replace=False)
                tree = build(idx, 0)
                for i in range(n):
                    path_sum[i] += path_length(tree, X[i], 0)
            mean_path = path_sum / trees
            score = 2.0 ** (-mean_path / c_factor(psi))
        else:
            d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(2))
            np.fill_diagonal(d, np.inf)
            nn = np.argsort(d, axis=1)[:, :neighbors]
            kdist = np.take_along_axis(d, nn[:, -1:], axis=1).ravel()
            reach = np.maximum(
                d[np.arange(n)[:, None], nn], kdist[nn])
            lrd = neighbors / reach.sum(1)
            score = (lrd[nn].mean(1) / lrd)
        threshold = float(np.quantile(score, 1 - contamination))
        is_anomaly = score >= threshold
        fields = ["isAnomaly", "threshold", "method", "seed"]
        row = {"isAnomaly": is_anomaly.reshape(-1, 1),
               "threshold": num(threshold), "method": method,
               "seed": num(seed)}
        info = StructArray(fields, [[row]])
        return multi_out(it, [score.reshape(-1, 1), info])

    return {"anomaly2": (
        anomaly2,
        "[score, info] = anomaly2(X, 'Method', 'iforest', 'Trees', 100)\n"
        "تشخیص ناهنجاری: جنگل ایزولاسیون زیرنمونه را با برش تصادفی "
        "ویژگی و آستانهٔ یکنواخت جدا می‌کند و امتیاز 2^(-E[h]/c(psi)) "
        "با نرمال‌سازی استاندارد c(psi) می‌دهد؛ ناهنجاری نزدیک 1 در "
        "برش‌های اندک جدا می‌شود. روش 'lof' چگالی دسترس‌پذیری محلی هر "
        "نقطه را با همسایه‌هایش می‌سنجد (درون‌نهاده نزدیک 1). "
        "info.isAnomaly کسر 'Contamination' برتر را نشانه می‌زند. "
        "بذر ثابت، نتیجهٔ قطعی می‌دهد.\n"
        "مثال: X = [randn(50,2); 8 8]; [s, info] = anomaly2(X, "
        "'Seed', 1)",
        (-1, 2), "یادگیری ماشین")}
