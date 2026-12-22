"""Phase 694: hyperparam -- cross-validated hyperparameter search.

[best, scores, info] = hyperparam(X, y, 'Model', 'ridge'|'knn', ...
    'Lambdas', grid, 'Ks', grid, 'Search', 'grid'|'random', ...
    'Trials', t, 'Folds', k, 'Seed', s)
Tunes the ridge penalty (regression, mean squared error) or the
neighbour count of kNN classification (accuracy) by k-fold cross
validation.  Features are standardised inside each training fold so
nothing leaks from the validation part; kNN folds are stratified.
'random' search draws log-uniform lambdas in [1e-6, 1e3] or uniform
odd k up to 31.  scores rows are [parameter, cvScore, cvStd] and
best is the winning parameter.  Deterministic for a fixed Seed.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def hyperparam(it, a):
        if len(a) < 2:
            raise EvalError("hyperparam دو ورودی می‌خواهد: "
                            "[best, s] = hyperparam(X, y)")
        X = np.asarray(H["as_array"](a[0]), dtype=float)
        y = np.asarray(H["as_array"](a[1]), dtype=float).ravel()
        if X.ndim != 2 or X.shape[0] != y.size or y.size < 4 \
                or not np.all(np.isfinite(X)) \
                or not np.all(np.isfinite(y)):
            raise EvalError("hyperparam: X ماتریس n×p و y بردار nتایی "
                            "متناهی است")
        n = y.size
        opts = H["name_value"]("hyperparam", a[2:], [
            "Model", "Lambdas", "Ks", "Search", "Trials", "Folds",
            "Seed"])
        model = H["text_of"](opts["Model"]).lower() \
            if "Model" in opts else "ridge"
        if model not in ("ridge", "knn"):
            raise EvalError("hyperparam: Model یا ridge یا knn است")
        search = H["text_of"](opts["Search"]).lower() \
            if "Search" in opts else "grid"
        if search not in ("grid", "random"):
            raise EvalError("hyperparam: Search یا grid یا random است")
        folds = int(float(H["scalar"](opts["Folds"]))) \
            if "Folds" in opts else 5
        trials = int(float(H["scalar"](opts["Trials"]))) \
            if "Trials" in opts else 20
        seed = int(float(H["scalar"](opts["Seed"]))) \
            if "Seed" in opts else 0
        if not 2 <= folds <= n or not 1 <= trials <= 10000 or seed < 0:
            raise EvalError("hyperparam: گزینه‌ای بیرون دامنه است")

        rng = np.random.default_rng(seed)
        if model == "ridge":
            if search == "random":
                params = 10 ** rng.uniform(-6, 3, trials)
            elif "Lambdas" in opts:
                params = np.asarray(H["as_array"](opts["Lambdas"]),
                                    dtype=float).ravel()
            else:
                params = 10.0 ** np.arange(-6, 4)
            if params.size == 0 or np.any(params < 0) \
                    or not np.all(np.isfinite(params)):
                raise EvalError("hyperparam: Lambdas نامنفی است")
        else:
            if search == "random":
                params = rng.choice(np.arange(1, 32, 2),
                                    size=min(trials, 16),
                                    replace=False).astype(float)
            elif "Ks" in opts:
                params = np.asarray(H["as_array"](opts["Ks"]),
                                    dtype=float).ravel()
            else:
                params = np.array([1, 3, 5, 7, 9, 11, 15], dtype=float)
            if params.size == 0 or np.any(params < 1) \
                    or np.any(params != np.round(params)):
                raise EvalError("hyperparam: Ks عدد صحیح مثبت است")
            params = np.unique(np.minimum(params, n - n // folds))

        # Fold assignment: stratified for kNN, shuffled otherwise.
        fold_id = np.zeros(n, dtype=int)
        if model == "knn":
            for cls in np.unique(y):
                idx = np.where(y == cls)[0]
                rng.shuffle(idx)
                fold_id[idx] = np.arange(len(idx)) % folds
        else:
            perm = rng.permutation(n)
            fold_id[perm] = np.arange(n) % folds

        def ridge_predict(Xtr, ytr, Xte, lam):
            mu, sd = Xtr.mean(0), Xtr.std(0)
            sd = np.where(sd > 0, sd, 1.0)
            Ztr = (Xtr - mu) / sd
            Zte = (Xte - mu) / sd
            ymu = ytr.mean()
            A = Ztr.T @ Ztr + lam * np.eye(X.shape[1])
            w = np.linalg.solve(A, Ztr.T @ (ytr - ymu))
            return ymu + Zte @ w

        def knn_predict(Xtr, ytr, Xte, k):
            mu, sd = Xtr.mean(0), Xtr.std(0)
            sd = np.where(sd > 0, sd, 1.0)
            Ztr = (Xtr - mu) / sd
            Zte = (Xte - mu) / sd
            d2 = ((Zte[:, None, :] - Ztr[None, :, :]) ** 2).sum(2)
            nn = np.argsort(d2, axis=1)[:, :k]
            classes = np.unique(ytr)
            out = np.zeros(len(Xte))
            for i in range(len(Xte)):
                votes = [np.sum(ytr[nn[i]] == c) for c in classes]
                out[i] = classes[int(np.argmax(votes))]
            return out

        rows = []
        for param in params:
            fold_scores = []
            for f in range(folds):
                te = fold_id == f
                tr = ~te
                if model == "ridge":
                    pred = ridge_predict(X[tr], y[tr], X[te], param)
                    fold_scores.append(np.mean((pred - y[te]) ** 2))
                else:
                    pred = knn_predict(X[tr], y[tr], X[te], int(param))
                    fold_scores.append(np.mean(pred == y[te]))
            rows.append([param, np.mean(fold_scores),
                         np.std(fold_scores)])
        scores = np.array(rows)
        if model == "ridge":
            best_i = int(np.argmin(scores[:, 1]))
        else:
            best_i = int(np.argmax(scores[:, 1]))
        fields = ["model", "metric", "folds", "bestScore",
                  "candidates", "seed"]
        row = {"model": model,
               "metric": "mse" if model == "ridge" else "accuracy",
               "folds": num(folds),
               "bestScore": num(scores[best_i, 1]),
               "candidates": num(len(params)), "seed": num(seed)}
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(scores[best_i, 0]), scores, info])

    return {"hyperparam": (
        hyperparam,
        "[best, scores, info] = hyperparam(X, y, 'Model', 'ridge')\n"
        "جست‌وجوی ابرپارامتر با اعتبارسنجی متقابل: جریمهٔ رگرسیون "
        "ریج (خطای مربعی میانگین) یا شمار همسایهٔ kNN طبقه‌بندی "
        "(درستی) تنظیم می‌شود؛ ویژگی‌ها درون هر فولد آموزشی "
        "استاندارد می‌شوند تا نشتی نباشد و فولدهای kNN طبقه‌ای‌اند. "
        "'Search'، 'random' لامبدای لگ‌یکنواخت یا k فرد تصادفی "
        "می‌کشد. سطرهای scores پارامتر و امتیاز و انحراف آن است. "
        "بذر ثابت، نتیجهٔ قطعی می‌دهد.\n"
        "مثال: X = (1:20)'; [best, s] = hyperparam(X, 2*X + 1, "
        "'Lambdas', [100 1 0.01 0.0001])",
        (-1, 3), "یادگیری ماشین")}
