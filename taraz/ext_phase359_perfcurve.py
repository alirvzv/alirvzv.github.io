"""Phase 359: perfcurve - ROC curve and AUC.

[X, Y, T, AUC, OPTROCPT, info] = perfcurve(labels, scores,
posclass).  Higher score means more positive.  Tied scores share
one threshold, so the trapezoidal AUC equals the Mann-Whitney
statistic with tie correction.  OPTROCPT is the ROC point closest
to (0, 1).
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

    def label_list(v):
        if isinstance(v, (CellArray, StringArray)):
            flat = [x for row in v.data for x in row]
            if not flat or not all(isinstance(x, str) for x in flat):
                err("perfcurve: برچسب‌ها بردار عددی یا سلول "
                    "رشته‌ها هستند")
            return flat, "text"
        if text_of(v) is not None:
            err("perfcurve: برچسب‌ها بردار عددی یا سلول رشته‌ها "
                "هستند")
        try:
            a = as_array(v)
        except EvalError:
            err("perfcurve: برچسب‌ها بردار عددی یا سلول رشته‌ها "
                "هستند")
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.size == 0:
            err("perfcurve: برچسب‌ها بردار عددی یا سلول رشته‌ها "
                "هستند")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err("perfcurve: برچسب‌ها حقیقی‌اند")
            a = a.real
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            err("perfcurve: برچسب‌ها متناهی باشند")
        flat = a.ravel(order="F") if a.shape[1] == 1 else a.ravel()
        return [float(x) for x in flat], "numeric"

    def perfcurve(it, a):
        if len(a) < 2:
            err("perfcurve دو ورودی می‌خواهد: "
                "[X, Y, T, AUC] = perfcurve(labels, scores, "
                "posclass)")
        labels, kind = label_list(a[0])
        n = len(labels)
        try:
            sa = as_array(a[1])
        except EvalError:
            err("perfcurve: scores بردار عددی است")
        if text_of(a[1]) is not None \
                or not isinstance(sa, np.ndarray) or sa.ndim != 2:
            err("perfcurve: scores بردار عددی است")
        if np.iscomplexobj(sa):
            if np.any(sa.imag != 0):
                err("perfcurve: scores حقیقی است")
            sa = sa.real
        scores = np.asarray(sa, dtype=float)
        scores = scores.ravel(order="F") \
            if scores.shape[1] == 1 else scores.ravel()
        if scores.size != n:
            err("perfcurve: scores به درازای برچسب‌ها باشد")
        if not np.all(np.isfinite(scores)):
            err("perfcurve: scores متناهی باشد (NaN و Inf نه)")
        rest = list(a[2:])
        posclass = None
        if rest and text_of(rest[0]) is not None \
                and kind == "numeric" \
                and text_of(rest[0]).strip().lower() in (
                    "positiveclass",):
            pass  # name-value form handled below
        elif rest:
            # Positional positive class: number or text.  A text
            # value that is an option name with numeric labels is
            # not a class, handled above.
            v = rest.pop(0)
            t = text_of(v)
            if t is not None:
                if kind != "text":
                    err("perfcurve: کلاس مثبت با برچسب عددی عدد "
                        "است")
                posclass = t
            else:
                try:
                    posclass = float(scalar(v))
                except EvalError:
                    err("perfcurve: کلاس مثبت عدد یا رشته است")
        opts = name_value("perfcurve", rest, ["PositiveClass"])
        if "PositiveClass" in opts:
            if posclass is not None:
                err("perfcurve: کلاس مثبت یک بار داده می‌شود")
            v = opts["PositiveClass"]
            t = text_of(v)
            posclass = t if t is not None else float(scalar(v))
        classes = sorted(set(labels))
        if len(classes) != 2:
            err("perfcurve: دقیقاً دو کلاس لازم است")
        if posclass is None:
            err("perfcurve: کلاس مثبت را بده: "
                "perfcurve(labels, scores, posclass)")
        if posclass not in classes:
            err("perfcurve: کلاس مثبت در برچسب‌ها نیست")
        y = np.array([1 if lab == posclass else 0
                      for lab in labels])
        n_pos = int(y.sum())
        n_neg = n - n_pos
        thresholds = [np.inf] + sorted(set(scores.tolist()),
                                       reverse=True) + [-np.inf]
        fpr, tpr = [], []
        for t in thresholds:
            pred = scores >= t
            tp = np.sum(pred & (y == 1))
            fp = np.sum(pred & (y == 0))
            tpr.append(tp / n_pos)
            fpr.append(fp / n_neg)
        fpr = np.array(fpr)
        tpr = np.array(tpr)
        thresholds = np.array(thresholds)
        auc = float(np.trapz(tpr, fpr))
        dist2 = fpr ** 2 + (1.0 - tpr) ** 2
        opt = int(np.argmin(dist2))
        opt_point = np.array([[fpr[opt], tpr[opt]]])
        info = StructArray(
            ["OptimalThreshold", "Sensitivity", "Specificity",
             "YoudenIndex", "NumPositive", "NumNegative"],
            [[{
                "OptimalThreshold": num(thresholds[opt]),
                "Sensitivity": num(tpr[opt]),
                "Specificity": num(1.0 - fpr[opt]),
                "YoudenIndex": num(tpr[opt] - fpr[opt]),
                "NumPositive": num(n_pos),
                "NumNegative": num(n_neg),
            }]])
        return multi_out(it, [fpr.reshape(-1, 1),
                              tpr.reshape(-1, 1),
                              thresholds.reshape(-1, 1),
                              num(auc), opt_point, info])

    return {"perfcurve": (
        perfcurve,
        "[X, Y, T, AUC, OPTROCPT, info] = perfcurve(labels, "
        "scores, posclass)\n"
        "منحنی ROC: X نرخ مثبت کاذب، Y نرخ مثبت درست و T "
        "آستانهٔ هر نقطه (امتیاز بزرگ‌تر مثبت‌تر؛ آستانه‌ها از "
        "Inf تا ‎-Inf‎ و امتیازهای برابر یک آستانه دارند، پس AUC "
        "ذوزنقه‌ای برابر آمارهٔ من-ویتنی با اصلاح تساوی است). "
        "OPTROCPT نزدیک‌ترین نقطه به (0,1) و info آستانهٔ بهینه "
        "و حساسیت و ویژگی و شاخص یودن آن نقطه را دارد.\n"
        "مثال: [X, Y, T, AUC] = perfcurve([1;1;2;2], "
        "[0.1;0.4;0.35;0.8], 2)",
        (-1, 6), "یادگیری ماشین")}
