"""Phase 348: fitcsvm - support vector machine trained by SMO.

Binary SVM with linear / RBF / polynomial kernels; more than two
classes are handled one-vs-one with pairwise Platt probabilities.
The dual is solved with Platt's sequential minimal optimization
(deterministic working-set choice: the partner maximising
|E_i - E_j|).  predictSVM returns label, decision score and
posterior probability.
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

    def kernel_matrix(A, B, kernel, scale, order):
        if kernel == "linear":
            return A @ B.T
        if kernel == "rbf":
            aa = np.sum(A ** 2, axis=1)[:, None]
            bb = np.sum(B ** 2, axis=1)[None, :]
            d2 = np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0)
            return np.exp(-d2 / (2.0 * scale ** 2))
        return (A @ B.T / A.shape[1] + 1.0) ** order

    def smo(K, y, C, tol=1e-4, max_sweeps=1000):
        """Platt SMO. y in {-1,+1}. Returns alpha, bias, sweeps."""
        m = len(y)
        alpha = np.zeros(m)
        b = 0.0
        quiet = 0
        sweeps = 0
        for sweeps in range(1, max_sweeps + 1):
            f = (alpha * y) @ K + b
            E = f - y
            changed = 0
            for i in range(m):
                ri = y[i] * E[i]
                if not ((ri < -tol and alpha[i] < C)
                        or (ri > tol and alpha[i] > 0)):
                    continue
                # Partners in decreasing |E_i - E_j| order; the
                # first that can actually move wins (Platt's
                # fallback hierarchy, deterministic).
                diff = np.abs(E - E[i])
                diff[i] = -1.0
                for j in np.argsort(-diff, kind="stable"):
                    j = int(j)
                    if diff[j] < 0:
                        continue
                    if y[i] != y[j]:
                        lo = max(0.0, alpha[j] - alpha[i])
                        hi = min(C, C + alpha[j] - alpha[i])
                    else:
                        lo = max(0.0, alpha[i] + alpha[j] - C)
                        hi = min(C, alpha[i] + alpha[j])
                    if lo >= hi:
                        continue
                    eta = 2.0 * K[i, j] - K[i, i] - K[j, j]
                    if eta >= -1e-12:
                        continue
                    aj = alpha[j] - y[j] * (E[i] - E[j]) / eta
                    aj = min(hi, max(lo, aj))
                    if abs(aj - alpha[j]) < 1e-8:
                        continue
                    ai = alpha[i] + y[i] * y[j] * (alpha[j] - aj)
                    dai, daj = ai - alpha[i], aj - alpha[j]
                    b1 = b - E[i] - y[i] * dai * K[i, i] \
                        - y[j] * daj * K[i, j]
                    b2 = b - E[j] - y[i] * dai * K[i, j] \
                        - y[j] * daj * K[j, j]
                    alpha[i], alpha[j] = ai, aj
                    if 0 < ai < C:
                        b = b1
                    elif 0 < aj < C:
                        b = b2
                    else:
                        b = 0.5 * (b1 + b2)
                    f = (alpha * y) @ K + b
                    E = f - y
                    changed += 1
                    break
            if changed == 0:
                quiet += 1
                if quiet >= 5:
                    break
            else:
                quiet = 0
        return alpha, float(b), sweeps

    def platt(f, y01):
        """Fit P(y=1|f) = 1/(1+exp(A f + B)) by Newton (Platt)."""
        npos = float(np.sum(y01 == 1))
        nneg = float(np.sum(y01 == 0))
        target = np.where(y01 == 1, (npos + 1) / (npos + 2),
                          1.0 / (nneg + 2))
        A, B = 0.0, np.log((nneg + 1) / (npos + 1))
        for _ in range(100):
            z = A * f + B
            p = 1.0 / (1.0 + np.exp(np.clip(z, -500, 500)))
            d = target - p
            gA = float(np.sum(f * d))
            gB = float(np.sum(d))
            w = p * (1.0 - p)
            hAA = float(np.sum(f * f * w)) + 1e-12
            hAB = float(np.sum(f * w))
            hBB = float(np.sum(w)) + 1e-12
            det = hAA * hBB - hAB * hAB
            if abs(det) < 1e-18:
                break
            dA = (hBB * gA - hAB * gB) / det
            dB = (hAA * gB - hAB * gA) / det
            A -= dA
            B -= dB
            if abs(dA) < 1e-10 and abs(dB) < 1e-10:
                break
        return float(A), float(B)

    def fitcsvm(it, a):
        if len(a) < 2:
            err("fitcsvm دو ورودی می‌خواهد: mdl = fitcsvm(X, y)")
        X = matrix("fitcsvm", a[0])
        n, p = X.shape
        if n > 3000:
            err("fitcsvm: ماتریس هسته برای بیش از 3000 مشاهده "
                "ساخته نمی‌شود؛ داده را کم کن")
        classes, codes, kind = labels("fitcsvm", a[1], n)
        k = len(classes)
        if k < 2:
            err("fitcsvm: دست‌کم دو کلاس لازم است")
        opts = name_value(
            "fitcsvm", list(a[2:]),
            ["KernelFunction", "KernelScale", "BoxConstraint",
             "PolynomialOrder", "Standardize"])
        kernel = "linear"
        if "KernelFunction" in opts:
            t = text_of(opts["KernelFunction"])
            if t is None or t.strip().lower() not in (
                    "linear", "rbf", "gaussian", "polynomial"):
                err("fitcsvm: KernelFunction یکی از linear، rbf و "
                    "polynomial است")
            kernel = t.strip().lower()
            if kernel == "gaussian":
                kernel = "rbf"
        scale = float(np.sqrt(p))
        if "KernelScale" in opts:
            v = opts["KernelScale"]
            t = text_of(v)
            if t is not None:
                if t.strip().lower() != "auto":
                    err("fitcsvm: KernelScale عدد مثبت یا 'auto' "
                        "است")
            else:
                try:
                    scale = float(scalar(v))
                except EvalError:
                    err("fitcsvm: KernelScale عدد مثبت یا 'auto' "
                        "است")
                if not scale > 0:
                    err("fitcsvm: KernelScale عدد مثبت است")
        C = 1.0
        if "BoxConstraint" in opts:
            try:
                C = float(scalar(opts["BoxConstraint"]))
            except EvalError:
                err("fitcsvm: BoxConstraint عدد مثبت است")
            if not C > 0:
                err("fitcsvm: BoxConstraint عدد مثبت است")
        order = 3
        if "PolynomialOrder" in opts:
            if kernel != "polynomial":
                err("fitcsvm: PolynomialOrder فقط با هستهٔ "
                    "polynomial است")
            try:
                v = float(scalar(opts["PolynomialOrder"]))
            except EvalError:
                err("fitcsvm: PolynomialOrder عدد صحیح مثبت است")
            if v != int(v) or v < 1:
                err("fitcsvm: PolynomialOrder عدد صحیح مثبت است")
            order = int(v)
        standardize = False
        if "Standardize" in opts:
            standardize = opt_bool("fitcsvm", opts, "Standardize")
        mu = X.mean(axis=0) if standardize else np.zeros(p)
        sigma = X.std(axis=0, ddof=1) if standardize and n > 1 \
            else np.ones(p)
        if np.any(sigma == 0):
            err("fitcsvm: ستون ثابت با Standardize معنا ندارد")
        Xs = (X - mu) / sigma
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
        alpha_signed = np.zeros((n, len(pairs)))
        bias = np.zeros(len(pairs))
        platt_ab = np.zeros((len(pairs), 2))
        is_sv = np.zeros(n, dtype=bool)
        for pi, (ci, cj) in enumerate(pairs):
            rows = np.where((codes == ci) | (codes == cj))[0]
            y = np.where(codes[rows] == cj, 1.0, -1.0)
            K = kernel_matrix(Xs[rows], Xs[rows], kernel, scale,
                              order)
            alpha, b, _ = smo(K, y, C)
            alpha_signed[rows, pi] = alpha * y
            bias[pi] = b
            is_sv[rows[alpha > 1e-6]] = True
            f = (alpha * y) @ K + b
            platt_ab[pi] = platt(f, (y > 0).astype(float))
        fields = {
            "ModelType": "fitcsvm",
            "KernelFunction": kernel,
            "KernelScale": num(scale),
            "BoxConstraint": num(C),
            "PolynomialOrder": num(order),
            "ClassNames": class_names(classes, kind),
            "LabelType": kind,
            "XTrain": Xs,
            "Mu": mu.reshape(1, -1),
            "Sigma": sigma.reshape(1, -1),
            "AlphaSigned": alpha_signed,
            "Bias": bias.reshape(-1, 1),
            "PairClasses": np.array(pairs, dtype=float) + 1,
            "PlattAB": platt_ab,
            "SupportVectors": X[is_sv],
            "IsSupportVector": is_sv.reshape(-1, 1),
            "NumSupportVectors": num(int(np.sum(is_sv))),
            "NumObservations": num(n),
            "NumPredictors": num(p),
        }
        if kernel == "linear" and k == 2:
            w = alpha_signed[:, 0] @ Xs
            fields["Weights"] = w.reshape(-1, 1)
            fields["MarginWidth"] = num(
                2.0 / np.linalg.norm(w)
                if np.linalg.norm(w) > 0 else float("inf"))
        mdl = StructArray(list(fields), [[fields]])
        # Training accuracy through the same decision rule.
        label, _, _ = decide(fields, X)
        fields["TrainingAccuracy"] = num(
            float(np.mean(label == codes)))
        return StructArray(list(fields), [[fields]])

    def decide(d, Xraw):
        classes, kind = model_classes(d)
        k = len(classes)
        mu = np.asarray(d["Mu"], dtype=float).ravel()
        sigma = np.asarray(d["Sigma"], dtype=float).ravel()
        Xs = (Xraw - mu) / sigma
        Xtr = np.asarray(d["XTrain"], dtype=float)
        kernel = d["KernelFunction"]
        scale = float(np.asarray(d["KernelScale"]).ravel()[0])
        order = int(float(np.asarray(
            d["PolynomialOrder"]).ravel()[0]))
        K = kernel_matrix(Xs, Xtr, kernel, scale, order)
        alpha_signed = np.asarray(d["AlphaSigned"], dtype=float)
        bias = np.asarray(d["Bias"], dtype=float).ravel()
        pair_classes = np.asarray(d["PairClasses"], dtype=float) \
            .astype(int) - 1
        platt_ab = np.asarray(d["PlattAB"], dtype=float)
        F = K @ alpha_signed + bias  # m x pairs
        m = Xraw.shape[0]
        votes = np.zeros((m, k))
        post = np.zeros((m, k))
        for pi, (ci, cj) in enumerate(pair_classes):
            f = F[:, pi]
            votes[:, cj] += f > 0
            votes[:, ci] += f <= 0
            A, B = platt_ab[pi]
            pj = 1.0 / (1.0 + np.exp(
                np.clip(A * f + B, -500, 500)))
            post[:, cj] += pj
            post[:, ci] += 1.0 - pj
        if k == 2:
            score = np.column_stack([-F[:, 0], F[:, 0]])
            post = post / post.sum(axis=1, keepdims=True)
            pred = (F[:, 0] > 0).astype(int)
        else:
            score = votes + 1e-6 * post
            post = post / np.maximum(
                post.sum(axis=1, keepdims=True), 1e-300)
            pred = np.argmax(score, axis=1)
        return pred, score, post

    def predict_svm(it, a):
        if len(a) != 2:
            err("predictSVM دو ورودی می‌خواهد: "
                "[label, score, posterior] = predictSVM(mdl, Xnew)")
        d = get_model("predictSVM", a[0], "fitcsvm")
        p = int(float(np.asarray(d["NumPredictors"]).ravel()[0]))
        Xnew = matrix("predictSVM", a[1], "Xnew")
        if Xnew.shape[1] != p:
            if Xnew.size == p:
                Xnew = Xnew.reshape(1, p)
            elif p == 1 and Xnew.shape[0] == 1:
                Xnew = Xnew.reshape(-1, 1)
            else:
                err("predictSVM: شمار ستون‌های Xnew با مدل "
                    "نمی‌خواند")
        classes, kind = model_classes(d)
        pred, score, post = decide(d, Xnew)
        return multi_out(it, [fmt_labels(pred, classes, kind),
                              score, post])

    cat = "یادگیری ماشین"
    return {
        "fitcsvm": (fitcsvm,
                    "mdl = fitcsvm(X, y, 'KernelFunction', 'rbf', "
                    "'BoxConstraint', 1)\n"
                    "ماشین بردار پشتیبان با حل دوگان به روش SMO: "
                    "KernelFunction یکی از linear (پیش‌فرض)، rbf و "
                    "polynomial (با PolynomialOrder) است؛ "
                    "KernelScale مقیاس هستهٔ RBF "
                    "(exp(-||x-z||^2/(2*scale^2))، پیش‌فرض "
                    "'auto' برابر sqrt(شمار ستون‌ها)) و "
                    "BoxConstraint جریمهٔ C است. Standardize "
                    "ستون‌ها را استاندارد می‌کند. بیش از دو کلاس "
                    "یک‌دربرابر‌یک حل می‌شود. مدل SupportVectors و "
                    "NumSupportVectors و TrainingAccuracy دارد و "
                    "برای هستهٔ خطی دودویی Weights و MarginWidth؛ "
                    "پیش‌بینی با predictSVM است.\n"
                    "مثال: mdl = fitcsvm([-2;-1;1;2], [1;1;2;2]); "
                    "[label, score] = predictSVM(mdl, 0.5)",
                    (-1, 1), cat),
        "predictSVM": (predict_svm,
                       "[label, score, posterior] = "
                       "predictSVM(mdl, Xnew)\n"
                       "پیش‌بینی مدل fitcsvm: برچسب، امتیاز تصمیم "
                       "(دودویی: ستون دوم f و ستون نخست -f؛ مثبت "
                       "یعنی کلاس دوم) و احتمال پسین پلات.\n"
                       "مثال: mdl = fitcsvm([-2;-1;1;2], "
                       "[1;1;2;2]); label = predictSVM(mdl, 3)",
                       (2, 3), cat),
    }
