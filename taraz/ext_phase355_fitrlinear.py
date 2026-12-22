"""Phase 355: fitrlinear - regularised linear regression by SGD.

Ridge or lasso penalty on standardised predictors (response also
standardised internally), minibatch SGD with a decaying step, or
the exact closed-form ridge solution.  The model carries Beta and
Intercept in raw units, so the core predict(mdl, Xnew) works.
Objective: (1/2n)||y - Xw||^2 + Lambda * penalty(w) on the
standardised scale.
"""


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

    def matrix(name, v, what="X"):
        if text_of(v) is not None:
            err(f"{name}: {what} ماتریس عددی است، نه رشته")
        try:
            a = as_array(v)
        except EvalError:
            err(f"{name}: {what} ماتریس عددی است")
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.shape[0] == 0 or a.shape[1] == 0:
            err(f"{name}: {what} ماتریس دادهٔ ناتهی است "
                "(هر سطر یک مشاهده)")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err(f"{name}: {what} باید حقیقی باشد")
            a = a.real
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            err(f"{name}: {what} باید متناهی باشد (NaN و Inf نه)")
        return a

    def fitrlinear(it, a):
        if len(a) < 2:
            err("fitrlinear دو ورودی می‌خواهد: "
                "mdl = fitrlinear(X, y)")
        X = matrix("fitrlinear", a[0])
        n, p = X.shape
        ya = matrix("fitrlinear", a[1], "y")
        y = ya.ravel(order="F") if ya.shape[1] == 1 else ya.ravel()
        if y.size != n:
            err("fitrlinear: y به درازای شمار سطرهای X باشد")
        opts = name_value(
            "fitrlinear", list(a[2:]),
            ["Regularization", "Lambda", "Solver", "Epochs",
             "LearnRate", "BatchSize", "Seed", "Decay"])
        reg = "ridge"
        if "Regularization" in opts:
            t = text_of(opts["Regularization"])
            if t is None or t.strip().lower() not in (
                    "ridge", "lasso"):
                err("fitrlinear: Regularization یا 'ridge' است "
                    "یا 'lasso'")
            reg = t.strip().lower()
        lam = 1e-4
        if "Lambda" in opts:
            try:
                lam = float(scalar(opts["Lambda"]))
            except EvalError:
                err("fitrlinear: Lambda عدد نامنفی است")
            if lam < 0:
                err("fitrlinear: Lambda عدد نامنفی است")
        solver = "sgd"
        if "Solver" in opts:
            t = text_of(opts["Solver"])
            if t is None or t.strip().lower() not in (
                    "sgd", "closedform", "closed-form"):
                err("fitrlinear: Solver یا 'sgd' است یا "
                    "'closedform'")
            solver = t.strip().lower().replace("-", "")
        if solver == "closedform" and reg == "lasso":
            err("fitrlinear: لاسو جواب بسته ندارد؛ Solver برابر "
                "'sgd' برگزین")
        epochs = 200
        if "Epochs" in opts:
            try:
                v = float(scalar(opts["Epochs"]))
            except EvalError:
                err("fitrlinear: Epochs عدد صحیح مثبت است")
            if v != int(v) or v < 1:
                err("fitrlinear: Epochs عدد صحیح مثبت است")
            epochs = int(v)
        learn_rate = 0.05
        if "LearnRate" in opts:
            try:
                learn_rate = float(scalar(opts["LearnRate"]))
            except EvalError:
                err("fitrlinear: LearnRate عدد مثبت است")
            if not learn_rate > 0:
                err("fitrlinear: LearnRate عدد مثبت است")
        batch = min(32, n)
        if "BatchSize" in opts:
            try:
                v = float(scalar(opts["BatchSize"]))
            except EvalError:
                err("fitrlinear: BatchSize عدد صحیح مثبت است")
            if v != int(v) or v < 1:
                err("fitrlinear: BatchSize عدد صحیح مثبت است")
            batch = min(int(v), n)
        seed = 0
        if "Seed" in opts:
            try:
                v = float(scalar(opts["Seed"]))
            except EvalError:
                err("fitrlinear: Seed عدد صحیح نامنفی است")
            if v != int(v) or v < 0:
                err("fitrlinear: Seed عدد صحیح نامنفی است")
            seed = int(v)
        decay = 0.001
        if "Decay" in opts:
            try:
                decay = float(scalar(opts["Decay"]))
            except EvalError:
                err("fitrlinear: Decay عدد نامنفی است")
            if decay < 0:
                err("fitrlinear: Decay عدد نامنفی است")
        mu = X.mean(axis=0)
        sigma = X.std(axis=0, ddof=1) if n > 1 else np.ones(p)
        if np.any(sigma == 0):
            err("fitrlinear: ستون ثابت معنا ندارد؛ حذفش کن")
        Xs = (X - mu) / sigma
        y_mean = float(y.mean())
        y_std = float(y.std(ddof=1)) if n > 1 else 1.0
        if y_std == 0:
            y_std = 1.0
        ys = (y - y_mean) / y_std

        def objective(w):
            r = ys - Xs @ w
            pen = 0.5 * np.sum(w ** 2) if reg == "ridge" \
                else np.sum(np.abs(w))
            return float(0.5 * np.mean(r ** 2) + lam * pen)

        loss_history = []
        if solver == "closedform":
            A = Xs.T @ Xs / n + lam * np.eye(p)
            w = np.linalg.solve(A, Xs.T @ ys / n)
            loss_history = [objective(w)]
            epochs_run = 1
        else:
            rng = np.random.default_rng(seed)
            w = np.zeros(p)
            step = 0
            for epoch in range(epochs):
                order = rng.permutation(n)
                for start in range(0, n, batch):
                    idx = order[start:start + batch]
                    grad = -(Xs[idx].T @ (ys[idx] - Xs[idx] @ w)) \
                        / len(idx)
                    eta = learn_rate / (1.0 + decay * step)
                    if reg == "ridge":
                        w = w - eta * (grad + lam * w)
                    else:
                        z = w - eta * grad
                        w = np.sign(z) * np.maximum(
                            np.abs(z) - eta * lam, 0.0)
                    step += 1
                loss_history.append(objective(w))
            epochs_run = epochs
        coef_std = w * y_std
        coef = coef_std / sigma
        bias = y_mean - float(coef @ mu)
        yhat = bias + X @ coef
        resid = y - yhat
        mse = float(np.mean(resid ** 2))
        ss_tot = float(np.sum((y - y_mean) ** 2))
        r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot \
            if ss_tot > 0 else float("nan")
        fields = {
            "ModelType": "fitrlinear",
            "Beta": np.concatenate([[bias], coef]).reshape(-1, 1),
            "Intercept": num(1),
            "Coef": coef.reshape(-1, 1),
            "Bias": num(bias),
            "CoefStd": coef_std.reshape(-1, 1),
            "Mu": mu.reshape(1, -1),
            "Sigma": sigma.reshape(1, -1),
            "Regularization": reg,
            "Lambda": num(lam),
            "Solver": solver,
            "EpochsRun": num(epochs_run),
            "LossHistory": np.array(loss_history).reshape(-1, 1),
            "TrainingMSE": num(mse),
            "RSquared": num(r2),
            "NumObservations": num(n),
            "NumPredictors": num(p),
        }
        return StructArray(list(fields), [[fields]])

    return {"fitrlinear": (
        fitrlinear,
        "mdl = fitrlinear(X, y, 'Regularization', 'ridge', "
        "'Lambda', 0.01)\n"
        "رگرسیون خطی منظم روی ستون‌های استانداردشده: "
        "Regularization یا 'ridge' (پیش‌فرض) یا 'lasso' و "
        "Lambda جریمه در هدف (1/2n)||y-Xw||^2 + Lambda*penalty "
        "است. Solver یا 'sgd' (پیش‌فرض، دسته‌های کوچک با "
        "Epochs و LearnRate و BatchSize و Seed تکرارپذیر) یا "
        "'closedform' (جواب دقیق ریج) است. مدل Beta و Intercept "
        "در واحد خام دارد، پس predict(mdl, Xnew) کار می‌کند؛ "
        "Coef و Bias و CoefStd و TrainingMSE و RSquared و "
        "LossHistory نیز هست.\n"
        "مثال: mdl = fitrlinear([1;2;3;4], [3;5;7;9], 'Lambda', "
        "0, 'Solver', 'closedform'); yhat = predict(mdl, 5)",
        (-1, 1), "یادگیری ماشین")}
