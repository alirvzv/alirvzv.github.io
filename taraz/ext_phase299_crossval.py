"""Phase 299: crossval - k-fold cross-validation.

Requested topic, name free in mr.BUILTINS.  Out-of-fold predictions
for linear, ridge and logistic regression; KFold = n is leave-one-
out; folds are shuffled with a seed (stratified for logistic);
reports fold and pooled MSE/RMSE/MAE/R2, and for logistic also
accuracy, log-loss, Brier score and AUC.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    scalar = H["scalar"]
    StructArray = H["StructArray"]

    def err(msg):
        raise EvalError(msg)

    def num(x):
        return np.array([[float(x)]])

    def crossval(it, a):
        if len(a) < 2:
            err("crossval دو ورودی می‌خواهد: [mse, info] = "
                "crossval(X, y, 'KFold', 5)")
        if text_of(a[0]) is not None or text_of(a[1]) is not None:
            err("crossval: X و y عددی‌اند، نه رشته")
        X = as_array(a[0])
        yv = as_array(a[1])
        if not isinstance(X, np.ndarray) or X.ndim != 2 \
                or X.size == 0:
            err("crossval: X ماتریس دوبعدی ناتهی است")
        if not isinstance(yv, np.ndarray) or yv.ndim != 2 \
                or min(yv.shape) != 1 or yv.size == 0:
            err("crossval: y بردار ناتهی است")
        for name, arr in (("X", X), ("y", yv)):
            if np.iscomplexobj(arr) and np.any(arr.imag != 0):
                err(f"crossval: {name} باید حقیقی باشد")
        X = X.real.astype(float) if np.iscomplexobj(X) \
            else X.astype(float)
        y = (yv.real if np.iscomplexobj(yv) else yv).ravel() \
            .astype(float)
        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            err("crossval: داده‌ها باید متناهی باشند")
        n, p = X.shape
        if len(y) != n:
            err("crossval: شمار سطرهای X و طول y یکی است")
        opts = name_value("crossval", list(a[2:]),
                          ["KFold", "Model", "Lambda", "Seed",
                           "Shuffle"])
        kfold, lam, seed, shuffle = 5, 1.0, 0, True
        model = "linear"
        if "KFold" in opts:
            try:
                v = float(scalar(opts["KFold"]))
            except EvalError:
                err("crossval: KFold عدد صحیح است")
            if v != int(v) or v < 2:
                err("crossval: KFold عدد صحیح دست‌کم 2 است "
                    "(KFold=n یعنی leave-one-out)")
            kfold = int(v)
        if kfold > n:
            err("crossval: KFold از شمار مشاهده‌ها بیشتر نمی‌شود")
        if "Model" in opts:
            t = text_of(opts["Model"])
            if t is None or t.strip().lower() not in (
                    "linear", "ridge", "logistic"):
                err("crossval: Model یکی از 'linear' و 'ridge' و "
                    "'logistic' است")
            model = t.strip().lower()
        if "Lambda" in opts:
            try:
                lam = float(scalar(opts["Lambda"]))
            except EvalError:
                err("crossval: Lambda عدد نامنفی است")
            if not np.isfinite(lam) or lam < 0:
                err("crossval: Lambda نامنفی است")
        if "Seed" in opts:
            try:
                v = float(scalar(opts["Seed"]))
            except EvalError:
                err("crossval: Seed عدد صحیح است")
            if v != int(v):
                err("crossval: Seed عدد صحیح است")
            seed = int(v)
        if "Shuffle" in opts:
            v = opts["Shuffle"]
            t = text_of(v)
            if t is not None:
                if t.strip().lower() in ("true", "on", "yes"):
                    shuffle = True
                elif t.strip().lower() in ("false", "off", "no"):
                    shuffle = False
                else:
                    err("crossval: Shuffle درست/نادرست است")
            else:
                try:
                    shuffle = bool(scalar(v))
                except EvalError:
                    err("crossval: Shuffle درست/نادرست است")
        if model == "logistic":
            if np.any((y != 0) & (y != 1)):
                err("crossval: برای مدل logistic برچسب‌ها 0 و 1 اند")
            if np.sum(y) < kfold or np.sum(1 - y) < kfold:
                err("crossval: هر رده دست‌کم KFold مشاهده می‌خواهد "
                    "(تاخوردگی طبقه‌ای)")

        rng = np.random.default_rng(seed)
        # Fold assignment: stratified round-robin for logistic,
        # plain round-robin otherwise (after optional shuffle).
        fold_id = np.zeros(n, dtype=int)
        if model == "logistic":
            for cls in (0.0, 1.0):
                idx = np.flatnonzero(y == cls)
                if shuffle:
                    idx = rng.permutation(idx)
                fold_id[idx] = np.arange(len(idx)) % kfold
        else:
            idx = rng.permutation(n) if shuffle else np.arange(n)
            fold_id[idx] = np.arange(n) % kfold

        def fit_predict(Xtr, ytr, Xte):
            mu = Xtr.mean(axis=0)
            sd = Xtr.std(axis=0, ddof=0)
            sd[sd == 0] = 1.0
            Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
            if model == "linear":
                Xd = np.hstack([np.ones((len(Ztr), 1)), Ztr])
                beta, *_ = np.linalg.lstsq(Xd, ytr, rcond=None)
                return np.hstack(
                    [np.ones((len(Zte), 1)), Zte]) @ beta
            if model == "ridge":
                ybar = ytr.mean()
                A = Ztr.T @ Ztr + lam * len(Ztr) * np.eye(p)
                beta = np.linalg.solve(A, Ztr.T @ (ytr - ybar))
                return ybar + Zte @ beta
            # Logistic by Newton with a small ridge for stability.
            Xd = np.hstack([np.ones((len(Ztr), 1)), Ztr])
            beta = np.zeros(p + 1)
            pen = np.diag([0.0] + [1e-6] * p)
            for _ in range(100):
                eta = np.clip(Xd @ beta, -35, 35)
                pr = 1.0 / (1.0 + np.exp(-eta))
                W = np.maximum(pr * (1 - pr), 1e-10)
                grad = Xd.T @ (ytr - pr) - pen @ beta
                hess = (Xd * W[:, None]).T @ Xd + pen
                step = np.linalg.solve(hess, grad)
                beta = beta + step
                if np.max(np.abs(step)) < 1e-10:
                    break
            eta = np.clip(np.hstack(
                [np.ones((len(Zte), 1)), Zte]) @ beta, -35, 35)
            return 1.0 / (1.0 + np.exp(-eta))

        oof = np.zeros(n)
        fold_mse = np.zeros(kfold)
        fold_sizes = np.zeros(kfold)
        for f in range(kfold):
            te = fold_id == f
            tr = ~te
            if np.sum(tr) <= p and model == "linear":
                err("crossval: در هر تا مشاهدهٔ آموزش برای مدل "
                    "خطی کافی نیست؛ KFold را کمتر کنید")
            oof[te] = fit_predict(X[tr], y[tr], X[te])
            fold_mse[f] = np.mean((y[te] - oof[te]) ** 2)
            fold_sizes[f] = np.sum(te)
        resid = y - oof
        mse = float(np.mean(resid ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot \
            if ss_tot > 0 else float("nan")
        if model == "logistic":
            pred_cls = (oof >= 0.5).astype(float)
            accuracy = float(np.mean(pred_cls == y))
            pc = np.clip(oof, 1e-15, 1 - 1e-15)
            logloss = float(-np.mean(y * np.log(pc)
                                     + (1 - y) * np.log(1 - pc)))
            # AUC by the rank (Mann-Whitney) formula with ties.
            order = np.argsort(oof)
            ranks = np.empty(n)
            ranks[order] = np.arange(1, n + 1)
            # Average ranks for ties.
            sorted_oof = oof[order]
            i = 0
            while i < n:
                j = i
                while j + 1 < n and sorted_oof[j + 1] == sorted_oof[i]:
                    j += 1
                if j > i:
                    ranks[order[i:j + 1]] = np.mean(
                        ranks[order[i:j + 1]])
                i = j + 1
            npos = np.sum(y == 1)
            nneg = n - npos
            auc = float((ranks[y == 1].sum()
                         - npos * (npos + 1) / 2) / (npos * nneg))
        else:
            accuracy = logloss = auc = float("nan")
        info = StructArray(
            ["rmse", "mae", "r2", "foldMSE", "foldSizes", "foldId",
             "oofPredictions", "accuracy", "logloss", "auc",
             "model", "kfold"],
            [[{
                "rmse": num(math.sqrt(mse)),
                "mae": num(np.mean(np.abs(resid))),
                "r2": num(r2),
                "foldMSE": fold_mse.reshape(-1, 1),
                "foldSizes": fold_sizes.reshape(-1, 1),
                "foldId": (fold_id + 1).astype(float).reshape(-1, 1),
                "oofPredictions": oof.reshape(-1, 1),
                "accuracy": num(accuracy),
                "logloss": num(logloss),
                "auc": num(auc),
                "model": model,
                "kfold": num(kfold),
            }]])
        return multi_out(it, [num(mse), info])

    return {"crossval": (
        crossval,
        "[mse, info] = crossval(X, y, 'KFold', 5, 'Model', "
        "'linear', 'Seed', 0)\n"
        "اعتبارسنجی متقاطع k تایی: هر مشاهده یک بار با مدلی که "
        "ندیده‌اش پیش‌بینی می‌شود و mse میانگین مربع خطای بیرون‌تا "
        "است (KFold=n یعنی leave-one-out). Model یکی از 'linear' و "
        "'ridge' (با Lambda) و 'logistic' است؛ برای لجستیک تاها "
        "طبقه‌ای‌اند و info دقت و logloss و auc هم دارد. info "
        "دارای rmse و mae و r2 و foldMSE و oofPredictions است. "
        "ستون‌ها در هر تا استاندارد می‌شوند تا نشت داده نباشد.\n"
        "مثال: [mse, info] = crossval([1; 2; 3; 4; 5; 6; 7; 8], "
        "[2; 4; 5; 4; 5; 7; 8; 9], 'KFold', 4)",
        (-1, 2), "آمار و احتمال")}
