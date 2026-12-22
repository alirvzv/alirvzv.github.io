"""Phase 346: fitcdiscr - discriminant analysis (LDA/QDA family).

fitctree already exists in the core, so this phase takes the strong
neighbouring classifier MATLAB calls fitcdiscr: linear, quadratic,
diagonal and pseudo (singular-covariance) discriminant analysis with
covariance shrinkage (Gamma) and class priors.  predictDiscr is the
companion predictor (the core predict dispatches only on core model
fields, so extension models carry their own predictor).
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

    def opt_scalar(name, opts, key, what):
        try:
            return float(scalar(opts[key]))
        except EvalError:
            err(f"{name}: {key} {what} است")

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

    TYPES = ("linear", "quadratic", "diaglinear", "diagquadratic",
             "pseudolinear", "pseudoquadratic")

    def fitcdiscr(it, a):
        if len(a) < 2:
            err("fitcdiscr دو ورودی می‌خواهد: "
                "mdl = fitcdiscr(X, y)")
        X = matrix("fitcdiscr", a[0])
        n, p = X.shape
        classes, codes, kind = labels("fitcdiscr", a[1], n)
        k = len(classes)
        if k < 2:
            err("fitcdiscr: دست‌کم دو کلاس لازم است")
        opts = name_value("fitcdiscr", list(a[2:]),
                          ["DiscrimType", "Gamma", "Prior"])
        dtype = "linear"
        if "DiscrimType" in opts:
            t = text_of(opts["DiscrimType"])
            if t is None or t.strip().lower() not in TYPES:
                err("fitcdiscr: DiscrimType یکی از "
                    + "، ".join(TYPES) + " است")
            dtype = t.strip().lower()
        gamma = 0.0
        if "Gamma" in opts:
            gamma = opt_scalar("fitcdiscr", opts, "Gamma",
                               "عدد میان 0 و 1")
            if not 0.0 <= gamma <= 1.0:
                err("fitcdiscr: Gamma میان 0 و 1 است")
        counts = np.bincount(codes, minlength=k).astype(float)
        if np.any(counts == 0):
            err("fitcdiscr: کلاسی بی‌مشاهده است")
        prior = counts / n
        if "Prior" in opts:
            v = opts["Prior"]
            t = text_of(v)
            if t is not None:
                if t.strip().lower() == "uniform":
                    prior = np.full(k, 1.0 / k)
                elif t.strip().lower() != "empirical":
                    err("fitcdiscr: Prior یا 'empirical' است یا "
                        "'uniform' یا بردار احتمال")
            else:
                pv = matrix("fitcdiscr", v, "Prior").ravel()
                if pv.size != k or np.any(pv <= 0):
                    err("fitcdiscr: بردار Prior به درازای شمار "
                        "کلاس‌ها و همه مثبت باشد")
                prior = pv / pv.sum()
        mu = np.zeros((k, p))
        covs = []
        pooled = np.zeros((p, p))
        for c in range(k):
            rows = X[codes == c]
            mu[c] = rows.mean(axis=0)
            cen = rows - mu[c]
            pooled += cen.T @ cen
            covs.append((cen.T @ cen) / (len(rows) - 1)
                        if len(rows) > 1 else np.zeros((p, p)))
        dof = n - k
        if dof < 1 and dtype in ("linear", "diaglinear",
                                 "pseudolinear"):
            err("fitcdiscr: برای نوع خطی مشاهده‌ها از شمار "
                "کلاس‌ها بیشتر باشند")
        pooled = pooled / dof if dof >= 1 else pooled
        diag = dtype.startswith("diag")
        pseudo = dtype.startswith("pseudo")
        quad = dtype.endswith("quadratic")
        use = covs if quad else [pooled] * k
        # Gamma shrinks each covariance toward its diagonal.
        shrunk = []
        for cov in use:
            c2 = (1.0 - gamma) * cov + gamma * np.diag(np.diag(cov))
            if diag:
                c2 = np.diag(np.diag(c2))
            shrunk.append((c2 + c2.T) / 2.0)
        # Precompute precision / log-determinant; pseudo types use
        # the eigendecomposition with a rank tolerance, the strict
        # types refuse a singular covariance.
        precisions, logdets = [], []
        for c, cov in enumerate(shrunk):
            w, vec = np.linalg.eigh(cov)
            tol = max(p, 1) * np.finfo(float).eps * max(
                float(np.max(np.abs(w))) if p else 0.0, 1e-300)
            if np.min(w) <= tol:
                if not pseudo:
                    err("fitcdiscr: ماتریس کوواریانس تکین است؛ "
                        "Gamma بزرگ‌تر، نوع diag یا pseudo برگزین")
                keep = w > tol
                if not np.any(keep):
                    err("fitcdiscr: کوواریانس کلاسی صفر است "
                        "(همهٔ مشاهده‌های کلاس یکسان‌اند)")
                inv_w = np.where(keep, 1.0 / np.where(keep, w, 1.0),
                                 0.0)
                precisions.append((vec * inv_w) @ vec.T)
                logdets.append(float(np.sum(np.log(w[keep]))))
            else:
                precisions.append((vec / w) @ vec.T)
                logdets.append(float(np.sum(np.log(w))))
        fields = {
            "ModelType": "fitcdiscr",
            "DiscrimType": dtype,
            "Mu": mu,
            "Sigma": CellArray([[c] for c in shrunk]),
            "Precision": CellArray([[q] for q in precisions]),
            "LogDeterminant": np.array(logdets).reshape(-1, 1),
            "ClassNames": class_names(classes, kind),
            "LabelType": kind,
            "Prior": prior.reshape(1, -1),
            "Gamma": num(gamma),
            "NumObservations": num(n),
            "NumPredictors": num(p),
        }
        return StructArray(list(fields), [[fields]])

    def predict_discr(it, a):
        if len(a) != 2:
            err("predictDiscr دو ورودی می‌خواهد: "
                "[label, posterior] = predictDiscr(mdl, Xnew)")
        d = get_model("predictDiscr", a[0], "fitcdiscr")
        classes, kind = model_classes(d)
        mu = np.asarray(d["Mu"], dtype=float)
        p = mu.shape[1]
        Xnew = matrix("predictDiscr", a[1], "Xnew")
        if Xnew.shape[1] != p:
            if Xnew.size == p:
                Xnew = Xnew.reshape(1, p)
            elif p == 1 and Xnew.shape[0] == 1:
                Xnew = Xnew.reshape(-1, 1)
            else:
                err("predictDiscr: شمار ستون‌های Xnew با مدل "
                    "نمی‌خواند")
        prec = [np.asarray(row[0], dtype=float)
                for row in d["Precision"].data]
        logdet = np.asarray(d["LogDeterminant"], dtype=float).ravel()
        prior = np.asarray(d["Prior"], dtype=float).ravel()
        k = len(classes)
        logp = np.zeros((Xnew.shape[0], k))
        for c in range(k):
            cen = Xnew - mu[c]
            maha = np.sum((cen @ prec[c]) * cen, axis=1)
            logp[:, c] = (-0.5 * (logdet[c] + maha)
                          + np.log(prior[c]))
        mx = logp.max(axis=1, keepdims=True)
        post = np.exp(logp - mx)
        post /= post.sum(axis=1, keepdims=True)
        pred = np.argmax(post, axis=1)
        return multi_out(it, [fmt_labels(pred, classes, kind), post,
                              logp])

    cat = "یادگیری ماشین"
    return {
        "fitcdiscr": (fitcdiscr,
                      "mdl = fitcdiscr(X, y, 'DiscrimType', 'quadratic')\n"
                      "تحلیل متمایزساز: DiscrimType یکی از linear "
                      "(پیش‌فرض، کوواریانس مشترک LDA)، quadratic "
                      "(کوواریانس هر کلاس QDA)، diaglinear، "
                      "diagquadratic، pseudolinear و pseudoquadratic "
                      "(برای کوواریانس تکین با شبه‌وارون) است. Gamma "
                      "در [0,1] کوواریانس را به سوی قطرش منقبض "
                      "می‌کند و Prior یا 'empirical' (پیش‌فرض) یا "
                      "'uniform' یا بردار احتمال است. مدل Mu و Sigma "
                      "و Prior و ClassNames دارد و پیش‌بینی با "
                      "predictDiscr است. (fitctree در هسته هست؛ این "
                      "فاز همسایهٔ قوی آن، fitcdiscr، است.)\n"
                      "مثال: mdl = fitcdiscr([0;1;2;8;9;10], "
                      "[1;1;1;2;2;2]); [label, post] = "
                      "predictDiscr(mdl, 5)",
                      (-1, 1), cat),
        "predictDiscr": (predict_discr,
                         "[label, posterior, logp] = "
                         "predictDiscr(mdl, Xnew)\n"
                         "پیش‌بینی مدل fitcdiscr: برچسب هر سطر Xnew، "
                         "احتمال پسین هر کلاس (سطرها جمعشان 1) و "
                         "لگاریتم چگالی مشترک با پیشین.\n"
                         "مثال: mdl = fitcdiscr([0;1;8;9], "
                         "[1;1;2;2]); label = predictDiscr(mdl, 7)",
                         (2, 3), cat),
    }
