"""Phase 349: fitcgp - Gaussian process classification.

fitcknn already exists in the core, so this phase takes fitcgp:
binary GP classification with the Laplace approximation (Newton
mode-finding, GPML formulation), RBF-ARD kernel, predictive
probabilities through the probit approximation of the sigmoid
integral.  More than two classes use one-vs-rest.  predictGP is
the companion predictor.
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
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]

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

    def labels(name, v, n):
        if isinstance(v, (CellArray, StringArray)):
            flat = [x for row in v.data for x in row]
            if len(flat) != n or not all(
                    isinstance(x, str) for x in flat):
                err(f"{name}: برچسب‌ها به درازای شمار سطرهای X "
                    "باشند")
            classes = sorted(set(flat))
            kind = "string" if isinstance(v, StringArray) else "cell"
            return classes, np.array(
                [classes.index(x) for x in flat]), kind
        if text_of(v) is not None:
            err(f"{name}: برچسب‌ها بردار عددی یا سلول رشته‌ها هستند")
        a = matrix(name, v, "y")
        flat = a.ravel(order="F") if a.shape[1] == 1 else a.ravel()
        if flat.size != n:
            err(f"{name}: برچسب‌ها به درازای شمار سطرهای X باشند")
        classes = sorted(set(float(x) for x in flat))
        return classes, np.array(
            [classes.index(float(x)) for x in flat]), "numeric"

    def fmt_labels(codes, classes, kind):
        codes = np.asarray(codes, dtype=int).ravel()
        if kind == "numeric":
            return np.array([classes[c] for c in codes],
                            dtype=float).reshape(-1, 1)
        if kind == "string":
            return StringArray([[classes[c]] for c in codes])
        return CellArray([[classes[c]] for c in codes])

    def class_names(classes, kind):
        if kind == "numeric":
            return np.array(classes, dtype=float).reshape(-1, 1)
        return CellArray([[c] for c in classes])

    def opt_bool(name, opts, key):
        v = opts[key]
        t = text_of(v)
        if t is not None:
            if t.strip().lower() in ("true", "on", "yes"):
                return True
            if t.strip().lower() in ("false", "off", "no"):
                return False
            err(f"{name}: {key} یا true است یا false")
        try:
            return bool(scalar(v))
        except EvalError:
            err(f"{name}: {key} یا true است یا false")

    def get_model(name, v, typ):
        if not isinstance(v, StructArray) or v.size != 1 \
                or "ModelType" not in v.fields \
                or v.data[0][0].get("ModelType") != typ:
            err(f"{name}: ورودی نخست مدل {typ} است")
        return v.data[0][0]

    def model_classes(d):
        kind = d.get("LabelType", "numeric")
        raw = d["ClassNames"]
        if isinstance(raw, CellArray):
            return [row[0] for row in raw.data], kind
        return [float(x) for x in np.asarray(raw).ravel()], kind

    def kernel(A, B, ell, sigma_f):
        As = A / ell
        Bs = B / ell
        aa = np.sum(As ** 2, axis=1)[:, None]
        bb = np.sum(Bs ** 2, axis=1)[None, :]
        d2 = np.maximum(aa + bb - 2.0 * (As @ Bs.T), 0.0)
        return sigma_f ** 2 * np.exp(-0.5 * d2)

    def laplace(K, y01):
        """GPML Laplace approximation. Returns alpha, Wsqrt, L,
        log marginal likelihood approximation, iterations."""
        m = len(y01)
        f = np.zeros(m)
        alpha = np.zeros(m)
        L = np.eye(m)
        wsqrt = np.zeros(m)
        loglik_old = -np.inf
        iters = 0
        for iters in range(1, 101):
            pi = 1.0 / (1.0 + np.exp(-np.clip(f, -500, 500)))
            w = np.maximum(pi * (1.0 - pi), 1e-12)
            wsqrt = np.sqrt(w)
            B = np.eye(m) + (wsqrt[:, None] * K) * wsqrt[None, :]
            try:
                L = np.linalg.cholesky(B)
            except np.linalg.LinAlgError:
                L = np.linalg.cholesky(B + 1e-10 * np.eye(m))
            bvec = w * f + (y01 - pi)
            # alpha = b - W^1/2 B^-1 W^1/2 K b
            tmp = np.linalg.solve(L, wsqrt * (K @ bvec))
            tmp = np.linalg.solve(L.T, tmp)
            alpha = bvec - wsqrt * tmp
            f_new = K @ alpha
            pi_new = 1.0 / (1.0 + np.exp(
                -np.clip(f_new, -500, 500)))
            ll = float(np.sum(y01 * np.log(np.maximum(pi_new, 1e-15))
                              + (1 - y01) * np.log(
                                  np.maximum(1 - pi_new, 1e-15))))
            # Damped step if the log posterior decreased.
            step = 1.0
            while step > 1e-4:
                f_try = f + step * (f_new - f)
                pi_try = 1.0 / (1.0 + np.exp(
                    -np.clip(f_try, -500, 500)))
                ll_try = float(np.sum(
                    y01 * np.log(np.maximum(pi_try, 1e-15))
                    + (1 - y01) * np.log(
                        np.maximum(1 - pi_try, 1e-15))))
                if ll_try >= loglik_old - 1e-9 or step == 1.0 \
                        and loglik_old == -np.inf:
                    break
                step /= 2.0
            delta = np.max(np.abs(step * (f_new - f))) \
                if m else 0.0
            f = f + step * (f_new - f)
            loglik_old = ll_try
            if delta < 1e-8:
                break
        # Refresh alpha/L at the final f.
        pi = 1.0 / (1.0 + np.exp(-np.clip(f, -500, 500)))
        w = np.maximum(pi * (1.0 - pi), 1e-12)
        wsqrt = np.sqrt(w)
        B = np.eye(m) + (wsqrt[:, None] * K) * wsqrt[None, :]
        try:
            L = np.linalg.cholesky(B)
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky(B + 1e-10 * np.eye(m))
        bvec = w * f + (y01 - pi)
        tmp = np.linalg.solve(L.T, np.linalg.solve(
            L, wsqrt * (K @ bvec)))
        alpha = bvec - wsqrt * tmp
        ll = float(np.sum(y01 * np.log(np.maximum(pi, 1e-15))
                          + (1 - y01) * np.log(
                              np.maximum(1 - pi, 1e-15))))
        log_marg = -0.5 * float(alpha @ f) + ll \
            - float(np.sum(np.log(np.diag(L))))
        return alpha, wsqrt, L, log_marg, iters

    def fitcgp(it, a):
        if len(a) < 2:
            err("fitcgp دو ورودی می‌خواهد: mdl = fitcgp(X, y)")
        X = matrix("fitcgp", a[0])
        n, p = X.shape
        if n > 2000:
            err("fitcgp: ماتریس هسته برای بیش از 2000 مشاهده "
                "ساخته نمی‌شود؛ داده را کم کن")
        classes, codes, kind = labels("fitcgp", a[1], n)
        k = len(classes)
        if k < 2:
            err("fitcgp: دست‌کم دو کلاس لازم است")
        opts = name_value(
            "fitcgp", list(a[2:]),
            ["LengthScale", "SigmaF", "Standardize"])
        ell = np.ones(p)
        if "LengthScale" in opts:
            v = matrix("fitcgp", opts["LengthScale"],
                       "LengthScale").ravel()
            if v.size == 1:
                ell = np.full(p, float(v[0]))
            elif v.size == p:
                ell = v.astype(float)
            else:
                err("fitcgp: LengthScale یا اسکالر است یا برداری "
                    "به درازای شمار ستون‌ها")
            if np.any(ell <= 0):
                err("fitcgp: LengthScale مثبت است")
        sigma_f = 1.0
        if "SigmaF" in opts:
            try:
                sigma_f = float(scalar(opts["SigmaF"]))
            except EvalError:
                err("fitcgp: SigmaF عدد مثبت است")
            if not sigma_f > 0:
                err("fitcgp: SigmaF عدد مثبت است")
        standardize = True
        if "Standardize" in opts:
            standardize = opt_bool("fitcgp", opts, "Standardize")
        mu = X.mean(axis=0) if standardize else np.zeros(p)
        sigma = X.std(axis=0, ddof=1) if standardize and n > 1 \
            else np.ones(p)
        if np.any(sigma == 0):
            err("fitcgp: ستون ثابت با Standardize معنا ندارد")
        Xs = (X - mu) / sigma
        K = kernel(Xs, Xs, ell, sigma_f) + 1e-10 * np.eye(n)
        # Binary: one model for the second class.  Multiclass OvR.
        targets = [1] if k == 2 else list(range(k))
        alphas, wsqrt_list, L_list, log_margs = [], [], [], []
        for c in targets:
            y01 = (codes == c).astype(float)
            alpha, wsqrt, L, lm, _ = laplace(K, y01)
            alphas.append(alpha)
            wsqrt_list.append(wsqrt.reshape(-1, 1))
            L_list.append(L)
            log_margs.append(lm)
        fields = {
            "ModelType": "fitcgp",
            "ClassNames": class_names(classes, kind),
            "LabelType": kind,
            "XTrain": Xs,
            "Mu": mu.reshape(1, -1),
            "Sigma": sigma.reshape(1, -1),
            "LengthScale": ell.reshape(1, -1),
            "SigmaF": num(sigma_f),
            "Alpha": np.array(alphas).T,
            "Wsqrt": CellArray([[w] for w in wsqrt_list]),
            "CholB": CellArray([[L] for L in L_list]),
            "TargetClasses": np.array(targets, dtype=float)
                .reshape(-1, 1) + 1,
            "LogMarginalLikelihood": np.array(log_margs)
                .reshape(-1, 1),
            "NumObservations": num(n),
            "NumPredictors": num(p),
        }
        return StructArray(list(fields), [[fields]])

    def predict_gp(it, a):
        if len(a) != 2:
            err("predictGP دو ورودی می‌خواهد: "
                "[label, probability] = predictGP(mdl, Xnew)")
        d = get_model("predictGP", a[0], "fitcgp")
        classes, kind = model_classes(d)
        k = len(classes)
        p = int(float(np.asarray(d["NumPredictors"]).ravel()[0]))
        Xnew = matrix("predictGP", a[1], "Xnew")
        if Xnew.shape[1] != p:
            if Xnew.size == p:
                Xnew = Xnew.reshape(1, p)
            elif p == 1 and Xnew.shape[0] == 1:
                Xnew = Xnew.reshape(-1, 1)
            else:
                err("predictGP: شمار ستون‌های Xnew با مدل نمی‌خواند")
        mu = np.asarray(d["Mu"], dtype=float).ravel()
        sigma = np.asarray(d["Sigma"], dtype=float).ravel()
        Xs = (Xnew - mu) / sigma
        Xtr = np.asarray(d["XTrain"], dtype=float)
        ell = np.asarray(d["LengthScale"], dtype=float).ravel()
        sigma_f = float(np.asarray(d["SigmaF"]).ravel()[0])
        Ks = kernel(Xtr, Xs, ell, sigma_f)  # n x m
        alpha = np.asarray(d["Alpha"], dtype=float)
        targets = np.asarray(d["TargetClasses"], dtype=float) \
            .ravel().astype(int) - 1
        prob = np.zeros((Xnew.shape[0], k))
        for mi, c in enumerate(targets):
            wsqrt = np.asarray(d["Wsqrt"].data[mi][0],
                               dtype=float).ravel()
            L = np.asarray(d["CholB"].data[mi][0], dtype=float)
            mu_star = Ks.T @ alpha[:, mi]
            V = np.linalg.solve(L, wsqrt[:, None] * Ks)
            var = sigma_f ** 2 - np.sum(V ** 2, axis=0)
            var = np.maximum(var, 0.0)
            pc = 1.0 / (1.0 + np.exp(-np.clip(
                mu_star / np.sqrt(1.0 + np.pi * var / 8.0),
                -500, 500)))
            if k == 2:
                prob[:, 1] = pc
                prob[:, 0] = 1.0 - pc
            else:
                prob[:, c] = pc
        if k > 2:
            prob = prob / np.maximum(
                prob.sum(axis=1, keepdims=True), 1e-300)
        pred = np.argmax(prob, axis=1)
        return multi_out(it, [fmt_labels(pred, classes, kind), prob])

    cat = "یادگیری ماشین"
    return {
        "fitcgp": (fitcgp,
                   "mdl = fitcgp(X, y, 'LengthScale', 1, 'SigmaF', 1)\n"
                   "طبقه‌بندی فرایند گاوسی با تقریب لاپلاس: هستهٔ "
                   "RBF با LengthScale اسکالر یا بردار ARD و دامنهٔ "
                   "SigmaF؛ ستون‌ها پیش‌فرض استاندارد می‌شوند "
                   "(Standardize). دودویی یک مدل برای کلاس دوم و "
                   "چندکلاسه یک‌دربرابر‌بقیه است. مدل "
                   "LogMarginalLikelihood دارد؛ پیش‌بینی با "
                   "predictGP است و دور از داده احتمال به 0.5 "
                   "میل می‌کند (عدم‌قطعیت صادقانه). (fitcknn در "
                   "هسته هست؛ این فاز همسایهٔ قوی آن، fitcgp، "
                   "است.)\n"
                   "مثال: mdl = fitcgp([0;0.5;5;5.5], [1;1;2;2]); "
                   "[label, prob] = predictGP(mdl, 5)",
                   (-1, 1), cat),
        "predictGP": (predict_gp,
                      "[label, probability] = predictGP(mdl, Xnew)\n"
                      "پیش‌بینی مدل fitcgp: برچسب و احتمال هر کلاس "
                      "با انتگرال تقریبی سیگموید روی پسین گاوسی.\n"
                      "مثال: mdl = fitcgp([0;0.5;5;5.5], "
                      "[1;1;2;2]); label = predictGP(mdl, 0)",
                      (2, 2), cat),
    }
