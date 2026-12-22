"""Phase 695: automl -- automatic model selection by cross-validation.

[pred, info] = automl(X, y, 'Task', 'auto'|'classification'|...
    'regression', 'Folds', k, 'TestX', Xt, 'Seed', s)
Candidates are fitted and compared by k-fold CV (stratified for
classification, standardisation inside each fold): classification
tries multinomial logistic regression, kNN, a CART tree, a bagged
random forest and Gaussian naive Bayes; regression tries ridge,
kNN, CART and random forest.  The winner is refitted on all data
and pred holds its predictions for TestX (or for X itself when no
TestX is given).  info is the leaderboard: model names, CV scores,
the winning model and task.  Deterministic for a fixed Seed.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    # ---- CART (shared by tree and forest, both tasks) ----
    def tree_fit(X, y, classification, max_depth, min_leaf, rng,
                 feat_frac=1.0):
        n, p = X.shape

        def leaf_value(idx):
            if classification:
                vals, cnts = np.unique(y[idx], return_counts=True)
                return vals[np.argmax(cnts)]
            return y[idx].mean()

        def impurity(idx):
            if len(idx) == 0:
                return 0.0
            if classification:
                _, cnts = np.unique(y[idx], return_counts=True)
                pr = cnts / cnts.sum()
                return len(idx) * (1 - np.sum(pr ** 2))
            return np.sum((y[idx] - y[idx].mean()) ** 2)

        def build(idx, depth):
            node = {"value": leaf_value(idx)}
            if depth >= max_depth or len(idx) < 2 * min_leaf \
                    or np.all(y[idx] == y[idx[0]]):
                return node
            base = impurity(idx)
            m = max(1, int(round(feat_frac * p)))
            feats = rng.choice(p, size=m, replace=False) \
                if m < p else np.arange(p)
            best = None
            for j in feats:
                col = X[idx, j]
                uniq = np.unique(col)
                if len(uniq) < 2:
                    continue
                cand = (uniq[:-1] + uniq[1:]) / 2
                if len(cand) > 32:
                    cand = np.quantile(cand, np.linspace(0, 1, 32))
                for th in cand:
                    left = idx[col <= th]
                    right = idx[col > th]
                    if len(left) < min_leaf or len(right) < min_leaf:
                        continue
                    gain = base - impurity(left) - impurity(right)
                    if best is None or gain > best[0]:
                        best = (gain, j, th, left, right)
            if best is None or best[0] <= 1e-12:
                return node
            _, j, th, left, right = best
            node.update({"feat": j, "th": th,
                         "left": build(left, depth + 1),
                         "right": build(right, depth + 1)})
            return node

        return build(np.arange(n), 0)

    def tree_predict(node, X):
        out = np.zeros(len(X))
        for i in range(len(X)):
            nd = node
            while "feat" in nd:
                nd = nd["left"] if X[i, nd["feat"]] <= nd["th"] \
                    else nd["right"]
            out[i] = nd["value"]
        return out

    def automl(it, a):
        if len(a) < 2:
            raise EvalError("automl دو ورودی می‌خواهد: "
                            "[pred, info] = automl(X, y)")
        X = np.asarray(H["as_array"](a[0]), dtype=float)
        y = np.asarray(H["as_array"](a[1]), dtype=float).ravel()
        if X.ndim != 2 or X.shape[0] != y.size or y.size < 10 \
                or not np.all(np.isfinite(X)) \
                or not np.all(np.isfinite(y)):
            raise EvalError("automl: X ماتریس n×p و y بردار nتایی "
                            "متناهی با دست‌کم 10 نمونه است")
        n, p = X.shape
        opts = H["name_value"]("automl", a[2:], [
            "Task", "Folds", "TestX", "Seed", "Trees"])
        task = H["text_of"](opts["Task"]).lower() \
            if "Task" in opts else "auto"
        if task not in ("auto", "classification", "regression"):
            raise EvalError("automl: Task یکی از auto و "
                            "classification و regression است")
        if task == "auto":
            task = "classification" if len(np.unique(y)) <= 10 \
                and np.all(y == np.round(y)) else "regression"
        folds = int(float(H["scalar"](opts["Folds"]))) \
            if "Folds" in opts else 5
        trees = int(float(H["scalar"](opts["Trees"]))) \
            if "Trees" in opts else 25
        seed = int(float(H["scalar"](opts["Seed"]))) \
            if "Seed" in opts else 0
        if not 2 <= folds <= n or not 1 <= trees <= 500 or seed < 0:
            raise EvalError("automl: گزینه‌ای بیرون دامنه است")
        test_x = None
        if "TestX" in opts:
            test_x = np.asarray(H["as_array"](opts["TestX"]),
                                dtype=float)
            if test_x.ndim == 1:
                test_x = test_x.reshape(1, -1)
            if test_x.ndim != 2 or test_x.shape[1] != p \
                    or not np.all(np.isfinite(test_x)):
                raise EvalError("automl: TestX ماتریس با همان شمار "
                                "ستون X است")

        classification = task == "classification"
        classes = np.unique(y) if classification else None
        rng = np.random.default_rng(seed)

        def fit_predict(name, Xtr, ytr, Xte, r):
            mu, sd = Xtr.mean(0), Xtr.std(0)
            sd = np.where(sd > 0, sd, 1.0)
            Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
            if name == "logistic":
                Y1 = np.zeros((len(ytr), len(classes)))
                for ci, c in enumerate(classes):
                    Y1[ytr == c, ci] = 1
                W = np.zeros((p, len(classes)))
                b = np.zeros(len(classes))
                for _ in range(500):
                    S = Ztr @ W + b
                    S -= S.max(1, keepdims=True)
                    P = np.exp(S) / np.exp(S).sum(1, keepdims=True)
                    G = (P - Y1) / len(ytr)
                    W -= 0.5 * (Ztr.T @ G + 1e-4 * W)
                    b -= 0.5 * G.sum(0)
                return classes[np.argmax(Zte @ W + b, axis=1)]
            if name == "ridge":
                ymu = ytr.mean()
                w = np.linalg.solve(
                    Ztr.T @ Ztr + 1e-3 * np.eye(p),
                    Ztr.T @ (ytr - ymu))
                return ymu + Zte @ w
            if name == "knn":
                k = min(5, len(ytr))
                d2 = ((Zte[:, None, :] - Ztr[None, :, :]) ** 2).sum(2)
                nn = np.argsort(d2, axis=1)[:, :k]
                if classification:
                    out = np.zeros(len(Xte))
                    for i in range(len(Xte)):
                        vals, cnts = np.unique(ytr[nn[i]],
                                               return_counts=True)
                        out[i] = vals[np.argmax(cnts)]
                    return out
                return ytr[nn].mean(1)
            if name == "naivebayes":
                logp = np.zeros((len(Xte), len(classes)))
                for ci, c in enumerate(classes):
                    Xc = Ztr[ytr == c]
                    var = Xc.var(0) + 1e-9
                    logp[:, ci] = np.log(len(Xc) / len(ytr)) - 0.5 * (
                        np.log(2 * np.pi * var).sum()
                        + (((Zte - Xc.mean(0)) ** 2) / var).sum(1))
                return classes[np.argmax(logp, axis=1)]
            if name == "tree":
                node = tree_fit(Ztr, ytr, classification, 8, 2, r)
                return tree_predict(node, Zte)
            # forest
            preds = []
            for _ in range(trees):
                idx = r.integers(len(ytr), size=len(ytr))
                node = tree_fit(Ztr[idx], ytr[idx], classification,
                                10, 2, r, feat_frac=0.7)
                preds.append(tree_predict(node, Zte))
            preds = np.array(preds)
            if classification:
                out = np.zeros(len(Xte))
                for i in range(len(Xte)):
                    vals, cnts = np.unique(preds[:, i],
                                           return_counts=True)
                    out[i] = vals[np.argmax(cnts)]
                return out
            return preds.mean(0)

        names = ["logistic", "knn", "tree", "forest", "naivebayes"] \
            if classification else ["ridge", "knn", "tree", "forest"]
        fold_id = np.zeros(n, dtype=int)
        if classification:
            for c in classes:
                idx = np.where(y == c)[0]
                rng.shuffle(idx)
                fold_id[idx] = np.arange(len(idx)) % folds
        else:
            perm = rng.permutation(n)
            fold_id[perm] = np.arange(n) % folds
        cv = {}
        for name in names:
            fold_scores = []
            for f in range(folds):
                te, tr = fold_id == f, fold_id != f
                pred = fit_predict(name, X[tr], y[tr], X[te],
                                   np.random.default_rng(seed + f))
                if classification:
                    fold_scores.append(np.mean(pred == y[te]))
                else:
                    fold_scores.append(
                        -np.sqrt(np.mean((pred - y[te]) ** 2)))
            cv[name] = float(np.mean(fold_scores))
        best_name = max(names, key=lambda nm: cv[nm])
        target = test_x if test_x is not None else X
        pred = fit_predict(best_name, X, y, target,
                           np.random.default_rng(seed + 999))
        fields = ["bestModel", "task", "metric", "modelNames",
                  "cvScores", "bestScore", "folds", "seed"]
        row = {"bestModel": best_name, "task": task,
               "metric": "accuracy" if classification else "negRmse",
               "modelNames": CellArray([[nm] for nm in names]),
               "cvScores": np.array([cv[nm] for nm in names])
               .reshape(-1, 1),
               "bestScore": num(cv[best_name]),
               "folds": num(folds), "seed": num(seed)}
        info = StructArray(fields, [[row]])
        return multi_out(it, [pred.reshape(-1, 1), info])

    return {"automl": (
        automl,
        "[pred, info] = automl(X, y, 'TestX', Xt, 'Folds', 5)\n"
        "یادگیری خودکار: نامزدها با اعتبارسنجی متقابل سنجیده می‌شوند "
        "(طبقه‌بندی: لجستیک چندجمله‌ای، kNN، درخت CART، جنگل تصادفی "
        "کیسه‌ای و بیز سادهٔ گاوسی؛ رگرسیون: ریج، kNN، CART و جنگل)؛ "
        "استانداردسازی درون هر فولد است و فولدهای طبقه‌بندی طبقه‌ای. "
        "برنده روی همهٔ داده بازبرازش می‌شود و pred پیش‌بینی آن برای "
        "TestX است (بی‌آن، برای خود X). info جدول رده‌بندی نامزدها "
        "را دارد. بذر ثابت، نتیجهٔ قطعی می‌دهد.\n"
        "مثال: X = [randn(20,2); randn(20,2)+4]; y = [ones(20,1); "
        "2*ones(20,1)]; [pred, info] = automl(X, y, 'Seed', 1)",
        (-1, 2), "یادگیری ماشین")}
