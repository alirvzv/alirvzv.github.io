"""Phase 350: fitcnb - naive Bayes (Gaussian / multinomial /
Bernoulli) with Laplace smoothing and class priors.
predictNB returns label and posterior probabilities.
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

    DIST = ("normal", "multinomial", "bernoulli", "mvmn")

    def fitcnb(it, a):
        if len(a) < 2:
            err("fitcnb دو ورودی می‌خواهد: mdl = fitcnb(X, y)")
        X = matrix("fitcnb", a[0])
        n, p = X.shape
        classes, codes, kind = labels("fitcnb", a[1], n)
        k = len(classes)
        if k < 2:
            err("fitcnb: دست‌کم دو کلاس لازم است")
        opts = name_value(
            "fitcnb", list(a[2:]),
            ["DistributionNames", "Distribution", "Alpha",
             "Prior", "VarSmoothing"])
        dist = "normal"
        key = "DistributionNames" if "DistributionNames" in opts \
            else "Distribution" if "Distribution" in opts else None
        if key:
            t = text_of(opts[key])
            if t is None or t.strip().lower() not in DIST:
                err("fitcnb: DistributionNames یکی از normal، "
                    "multinomial و bernoulli (mvmn) است")
            dist = t.strip().lower()
            if dist == "mvmn":
                dist = "bernoulli"
        alpha = 1.0
        if "Alpha" in opts:
            try:
                alpha = float(scalar(opts["Alpha"]))
            except EvalError:
                err("fitcnb: Alpha عدد مثبت است")
            if not alpha > 0:
                err("fitcnb: Alpha عدد مثبت است")
        var_smoothing = 1e-9
        if "VarSmoothing" in opts:
            try:
                var_smoothing = float(scalar(opts["VarSmoothing"]))
            except EvalError:
                err("fitcnb: VarSmoothing عدد نامنفی است")
            if var_smoothing < 0:
                err("fitcnb: VarSmoothing عدد نامنفی است")
        counts = np.bincount(codes, minlength=k).astype(float)
        prior = counts / n
        if "Prior" in opts:
            v = opts["Prior"]
            t = text_of(v)
            if t is not None:
                if t.strip().lower() == "uniform":
                    prior = np.full(k, 1.0 / k)
                elif t.strip().lower() != "empirical":
                    err("fitcnb: Prior یا 'empirical' است یا "
                        "'uniform' یا بردار احتمال")
            else:
                pv = matrix("fitcnb", v, "Prior").ravel()
                if pv.size != k or np.any(pv <= 0):
                    err("fitcnb: بردار Prior به درازای شمار "
                        "کلاس‌ها و همه مثبت باشد")
                prior = pv / pv.sum()
        fields = {
            "ModelType": "fitcnb",
            "DistributionNames": dist,
            "ClassNames": class_names(classes, kind),
            "LabelType": kind,
            "Prior": prior.reshape(1, -1),
            "Alpha": num(alpha),
            "NumObservations": num(n),
            "NumPredictors": num(p),
        }
        if dist == "normal":
            mu = np.zeros((k, p))
            var = np.zeros((k, p))
            for c in range(k):
                rows = X[codes == c]
                mu[c] = rows.mean(axis=0)
                var[c] = rows.var(axis=0, ddof=1) \
                    if len(rows) > 1 else np.zeros(p)
            floor = var_smoothing * float(np.max(var)) \
                if np.max(var) > 0 else var_smoothing
            var = var + floor
            if np.any(var <= 0):
                err("fitcnb: واریانس صفر با VarSmoothing صفر "
                    "معنا ندارد؛ VarSmoothing مثبت بده")
            fields["Mu"] = mu
            fields["Variance"] = var
            fields["Theta"] = np.zeros((k, p))
        elif dist == "multinomial":
            if np.any(X < 0):
                err("fitcnb: شمارش‌های چندجمله‌ای نامنفی‌اند")
            theta = np.zeros((k, p))
            for c in range(k):
                tot = X[codes == c].sum(axis=0)
                theta[c] = (tot + alpha) / (tot.sum() + alpha * p)
            fields["Theta"] = theta
            fields["Mu"] = np.zeros((k, p))
            fields["Variance"] = np.zeros((k, p))
        else:  # bernoulli
            if np.any((X != 0) & (X != 1)):
                err("fitcnb: دادهٔ برنولی فقط 0 و 1 است")
            theta = np.zeros((k, p))
            for c in range(k):
                rows = X[codes == c]
                theta[c] = (rows.sum(axis=0) + alpha) \
                    / (len(rows) + 2.0 * alpha)
            fields["Theta"] = theta
            fields["Mu"] = np.zeros((k, p))
            fields["Variance"] = np.zeros((k, p))
        return StructArray(list(fields), [[fields]])

    def predict_nb(it, a):
        if len(a) != 2:
            err("predictNB دو ورودی می‌خواهد: "
                "[label, posterior] = predictNB(mdl, Xnew)")
        d = get_model("predictNB", a[0], "fitcnb")
        classes, kind = model_classes(d)
        p = int(float(np.asarray(d["NumPredictors"]).ravel()[0]))
        Xnew = matrix("predictNB", a[1], "Xnew")
        if Xnew.shape[1] != p:
            if Xnew.size == p:
                Xnew = Xnew.reshape(1, p)
            elif p == 1 and Xnew.shape[0] == 1:
                Xnew = Xnew.reshape(-1, 1)
            else:
                err("predictNB: شمار ستون‌های Xnew با مدل نمی‌خواند")
        dist = d["DistributionNames"]
        if dist == "multinomial" and np.any(Xnew < 0):
            err("predictNB: شمارش‌های چندجمله‌ای نامنفی‌اند")
        if dist == "bernoulli" and np.any(
                (Xnew != 0) & (Xnew != 1)):
            err("predictNB: دادهٔ برنولی فقط 0 و 1 است")
        prior = np.asarray(d["Prior"], dtype=float).ravel()
        k = len(classes)
        logp = np.tile(np.log(prior), (Xnew.shape[0], 1))
        if dist == "normal":
            mu = np.asarray(d["Mu"], dtype=float)
            var = np.asarray(d["Variance"], dtype=float)
            for c in range(k):
                logp[:, c] += -0.5 * np.sum(
                    np.log(2.0 * np.pi * var[c])
                    + (Xnew - mu[c]) ** 2 / var[c], axis=1)
        elif dist == "multinomial":
            theta = np.asarray(d["Theta"], dtype=float)
            logp += Xnew @ np.log(theta).T
        else:
            theta = np.asarray(d["Theta"], dtype=float)
            logp += Xnew @ np.log(theta).T \
                + (1.0 - Xnew) @ np.log(1.0 - theta).T
        mx = logp.max(axis=1, keepdims=True)
        post = np.exp(logp - mx)
        post /= post.sum(axis=1, keepdims=True)
        pred = np.argmax(post, axis=1)
        return multi_out(it, [fmt_labels(pred, classes, kind), post,
                              logp])

    cat = "یادگیری ماشین"
    return {
        "fitcnb": (fitcnb,
                   "mdl = fitcnb(X, y, 'DistributionNames', "
                   "'multinomial')\n"
                   "بیز ساده: DistributionNames یکی از normal "
                   "(گاوسی، پیش‌فرض)، multinomial (شمارش نامنفی) و "
                   "bernoulli یا mvmn (دادهٔ 0/1) است. Alpha "
                   "هموارسازی لاپلاس (پیش‌فرض 1) و Prior یا "
                   "'empirical' یا 'uniform' یا بردار احتمال است؛ "
                   "VarSmoothing کف واریانس گاوسی است. مدل Mu و "
                   "Variance یا Theta و Prior دارد؛ پیش‌بینی با "
                   "predictNB است.\n"
                   "مثال: mdl = fitcnb([0;1;2;8;9;10], "
                   "[1;1;1;2;2;2]); [label, post] = "
                   "predictNB(mdl, 5)",
                   (-1, 1), cat),
        "predictNB": (predict_nb,
                      "[label, posterior, logp] = "
                      "predictNB(mdl, Xnew)\n"
                      "پیش‌بینی مدل fitcnb: برچسب، احتمال پسین هر "
                      "کلاس و لگاریتم احتمال مشترک.\n"
                      "مثال: mdl = fitcnb([0;1;8;9], [1;1;2;2]); "
                      "label = predictNB(mdl, 7)",
                      (2, 3), cat),
    }
