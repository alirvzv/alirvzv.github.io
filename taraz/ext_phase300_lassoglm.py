"""Phase 300: lassoglm - L1-penalised logistic regression.

Requested topic, name free in mr.BUILTINS.  Objective
-(1/n) loglik + lambda ||beta||_1 (intercept unpenalised, predictors
standardised) minimised by FISTA accelerated proximal gradient with
a Lipschitz constant from the largest eigenvalue of X'X/(4n), warm
starts along a decreasing lambda path, and stratified k-fold CV
deviance to pick lambdaMin and lambda1SE.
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

    def lassoglm(it, a):
        if len(a) < 2:
            err("lassoglm دو ورودی می‌خواهد: [B, info] = "
                "lassoglm(X, y, 'CV', 5)")
        if text_of(a[0]) is not None or text_of(a[1]) is not None:
            err("lassoglm: X و y عددی‌اند، نه رشته")
        X = as_array(a[0])
        yv = as_array(a[1])
        if not isinstance(X, np.ndarray) or X.ndim != 2 \
                or X.size == 0:
            err("lassoglm: X ماتریس دوبعدی ناتهی است")
        if not isinstance(yv, np.ndarray) or yv.ndim != 2 \
                or min(yv.shape) != 1 or yv.size == 0:
            err("lassoglm: y بردار برچسب 0 و 1 است")
        for name, arr in (("X", X), ("y", yv)):
            if np.iscomplexobj(arr) and np.any(arr.imag != 0):
                err(f"lassoglm: {name} باید حقیقی باشد")
        X = (X.real if np.iscomplexobj(X) else X).astype(float)
        y = (yv.real if np.iscomplexobj(yv) else yv).ravel() \
            .astype(float)
        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            err("lassoglm: داده‌ها باید متناهی باشند")
        n, p = X.shape
        if len(y) != n:
            err("lassoglm: شمار سطرهای X و طول y یکی است")
        if np.any((y != 0) & (y != 1)):
            err("lassoglm: برچسب‌ها 0 و 1 اند")
        if np.sum(y) == 0 or np.sum(y) == n:
            err("lassoglm: هر دو رده باید حاضر باشند")
        opts = name_value("lassoglm", list(a[2:]),
                          ["Lambda", "CV", "Seed", "NumLambda",
                           "LambdaRatio", "Standardize"])
        cv, seed, num_lambda, ratio, standardize = 5, 0, 25, 1e-3, True
        lambdas = None
        if "Lambda" in opts:
            lv = as_array(opts["Lambda"])
            if text_of(opts["Lambda"]) is not None \
                    or not isinstance(lv, np.ndarray) \
                    or min(lv.shape) != 1 or lv.size == 0:
                err("lassoglm: Lambda بردار مثبت است")
            lambdas = np.sort(lv.ravel().astype(float))[::-1]
            if not np.all(np.isfinite(lambdas)) \
                    or np.any(lambdas <= 0):
                err("lassoglm: Lambdaها مثبت و متناهی‌اند")
        for key in ("CV", "Seed", "NumLambda"):
            if key in opts:
                try:
                    v = float(scalar(opts[key]))
                except EvalError:
                    err(f"lassoglm: {key} عدد صحیح است")
                if v != int(v):
                    err(f"lassoglm: {key} عدد صحیح است")
                if key == "CV":
                    if v < 0 or v == 1:
                        err("lassoglm: CV صفر (بدون CV) یا دست‌کم "
                            "2 است")
                    cv = int(v)
                elif key == "Seed":
                    seed = int(v)
                else:
                    if v < 2:
                        err("lassoglm: NumLambda دست‌کم 2 است")
                    num_lambda = int(v)
        if "LambdaRatio" in opts:
            try:
                ratio = float(scalar(opts["LambdaRatio"]))
            except EvalError:
                err("lassoglm: LambdaRatio میان 0 و 1 است")
            if not 0 < ratio < 1:
                err("lassoglm: LambdaRatio میان 0 و 1 است")
        if "Standardize" in opts:
            v = opts["Standardize"]
            t = text_of(v)
            if t is not None:
                if t.strip().lower() in ("true", "on", "yes"):
                    standardize = True
                elif t.strip().lower() in ("false", "off", "no"):
                    standardize = False
                else:
                    err("lassoglm: Standardize درست/نادرست است")
            else:
                try:
                    standardize = bool(scalar(v))
                except EvalError:
                    err("lassoglm: Standardize درست/نادرست است")
        if cv > 0 and (np.sum(y) < cv or np.sum(1 - y) < cv):
            err("lassoglm: هر رده دست‌کم CV مشاهده می‌خواهد")

        def prepare(Xtr):
            mu = Xtr.mean(axis=0)
            sd = Xtr.std(axis=0, ddof=0) if standardize \
                else np.ones(p)
            sd = np.where(sd == 0, 1.0, sd)
            return mu, sd

        def fit_path(Xtr, ytr, lams):
            """Return (p+1) x L coefficients on the original scale."""
            mu, sd = prepare(Xtr)
            Z = (Xtr - mu) / sd
            ntr = len(ytr)
            # Lipschitz constant of the smooth part gradient:
            # lambda_max(Z'Z)/(4 ntr) plus intercept curvature 1/4.
            Zc = Z - Z.mean(axis=0)
            lmax = float(np.linalg.eigvalsh(Zc.T @ Zc)[-1]) \
                if p > 0 else 0.0
            L = lmax / (4.0 * ntr) + 0.25
            step = 1.0 / L
            beta = np.zeros(p)
            b0 = math.log(max(ytr.mean(), 1e-9)
                          / max(1 - ytr.mean(), 1e-9))
            out = np.zeros((p + 1, len(lams)))
            for li, lam in enumerate(lams):
                # FISTA with warm start.
                bk, b0k = beta.copy(), b0
                yk, y0k = beta.copy(), b0
                tk = 1.0
                for _ in range(1000):
                    eta = y0k + Z @ yk
                    pr = 1.0 / (1.0 + np.exp(-np.clip(eta, -35, 35)))
                    resid = pr - ytr
                    g0 = resid.mean()
                    g = Z.T @ resid / ntr
                    b0_new = y0k - step * g0
                    u = yk - step * g
                    beta_new = np.sign(u) * np.maximum(
                        np.abs(u) - step * lam, 0.0)
                    t_new = 0.5 * (1 + math.sqrt(1 + 4 * tk * tk))
                    mom = (tk - 1) / t_new
                    yk = beta_new + mom * (beta_new - bk)
                    y0k = b0_new + mom * (b0_new - b0k)
                    change = max(np.max(np.abs(beta_new - bk))
                                 if p else 0.0, abs(b0_new - b0k))
                    bk, b0k, tk = beta_new, b0_new, t_new
                    if change < 1e-9:
                        break
                beta, b0 = bk, b0k
                # Back to original scale.
                out[1:, li] = beta / sd
                out[0, li] = b0 - np.sum(beta * mu / sd)
            return out

        def deviance(Xte, yte, Bcol):
            eta = np.clip(Bcol[0] + Xte @ Bcol[1:], -35, 35)
            pr = np.clip(1.0 / (1.0 + np.exp(-eta)), 1e-15,
                         1 - 1e-15)
            return float(-2.0 * np.sum(yte * np.log(pr)
                                       + (1 - yte) * np.log(1 - pr)))

        if lambdas is None:
            mu, sd = prepare(X)
            Z = (X - mu) / sd
            grad0 = np.abs(Z.T @ (y - y.mean())) / n
            lam_max = float(grad0.max()) if p else 0.0
            if lam_max <= 0:
                err("lassoglm: هیچ متغیری با y همبسته نیست؛ "
                    "مسیر لاسو تهی است")
            lambdas = lam_max * ratio ** (
                np.arange(num_lambda) / (num_lambda - 1))
        B = fit_path(X, y, lambdas)
        dev = np.array([deviance(X, y, B[:, i])
                        for i in range(len(lambdas))])
        df = np.sum(np.abs(B[1:, :]) > 1e-10, axis=0).astype(float)
        if cv > 0:
            rng = np.random.default_rng(seed)
            fold_id = np.zeros(n, dtype=int)
            for cls in (0.0, 1.0):
                idx = np.flatnonzero(y == cls)
                idx = rng.permutation(idx)
                fold_id[idx] = np.arange(len(idx)) % cv
            fold_dev = np.zeros((cv, len(lambdas)))
            for f in range(cv):
                te = fold_id == f
                Bf = fit_path(X[~te], y[~te], lambdas)
                for i in range(len(lambdas)):
                    fold_dev[f, i] = deviance(X[te], y[te], Bf[:, i]) \
                        / np.sum(te)
            cv_dev = fold_dev.mean(axis=0)
            cv_se = fold_dev.std(axis=0, ddof=1) / math.sqrt(cv)
            i_min = int(np.argmin(cv_dev))
            within = np.flatnonzero(
                cv_dev <= cv_dev[i_min] + cv_se[i_min])
            i_1se = int(within[0])  # largest lambda within 1 SE
        else:
            cv_dev = np.full(len(lambdas), np.nan)
            cv_se = np.full(len(lambdas), np.nan)
            i_min = i_1se = -1
        info = StructArray(
            ["lambda", "deviance", "df", "cvDeviance", "cvSE",
             "lambdaMin", "lambda1SE", "indexMin", "index1SE",
             "interceptOnlyDeviance"],
            [[{
                "lambda": lambdas.reshape(-1, 1),
                "deviance": dev.reshape(-1, 1),
                "df": df.reshape(-1, 1),
                "cvDeviance": cv_dev.reshape(-1, 1),
                "cvSE": cv_se.reshape(-1, 1),
                "lambdaMin": num(lambdas[i_min]) if cv > 0
                             else num(np.nan),
                "lambda1SE": num(lambdas[i_1se]) if cv > 0
                             else num(np.nan),
                "indexMin": num(i_min + 1) if cv > 0 else num(np.nan),
                "index1SE": num(i_1se + 1) if cv > 0 else num(np.nan),
                "interceptOnlyDeviance": num(deviance(
                    X, y, np.array([math.log(y.mean()
                                             / (1 - y.mean()))]
                                    + [0.0] * p))),
            }]])
        return multi_out(it, [B, info])

    return {"lassoglm": (
        lassoglm,
        "[B, info] = lassoglm(X, y, 'CV', 5, 'NumLambda', 25)\n"
        "رگرسیون لجستیک با جریمهٔ L1 (لاسو): مسیر منظم‌سازی از "
        "بزرگ‌ترین لاندایی که همهٔ ضرایب صفرند تا LambdaRatio برابر "
        "آن، با FISTA و شروع گرم؛ B ماتریس (p+1) در L ضرایب روی "
        "مقیاس اصلی (سطر نخست عرض از مبدأ، بدون جریمه) و ستون‌ها "
        "هم‌تراز info.lambda نزولی‌اند. info دارای deviance و df "
        "(شمار ضرایب ناصفر) و cvDeviance طبقه‌ای و lambdaMin و "
        "lambda1SE است. ستون‌ها استاندارد می‌شوند مگر "
        "'Standardize', false.\n"
        "مثال: [B, info] = lassoglm([0 1; 1 0; 2 1; 3 0; 1 1; 2 0; "
        "0 0; 3 1; 1 0; 2 1], [0; 0; 1; 1; 0; 1; 0; 1; 0; 1], "
        "'CV', 2)",
        (-1, 2), "آمار و احتمال")}
