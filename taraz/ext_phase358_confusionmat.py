"""Phase 358: confusionmat - confusion matrix and metrics.

[C, order, info] = confusionmat(true, pred): rows are true
classes, columns predicted.  info carries per-class precision /
recall / F1, accuracy, balanced accuracy, macro and weighted F1,
Cohen's kappa and the multiclass Matthews correlation.
Zero-division metrics are reported as 0.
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

    def label_list(name, v, what):
        if isinstance(v, (CellArray, StringArray)):
            flat = [x for row in v.data for x in row]
            if not flat or not all(isinstance(x, str) for x in flat):
                err(f"{name}: {what} بردار عددی یا سلول رشته‌ها "
                    "است")
            kind = "string" if isinstance(v, StringArray) else "cell"
            return flat, kind
        if text_of(v) is not None:
            err(f"{name}: {what} بردار عددی یا سلول رشته‌ها است")
        try:
            a = as_array(v)
        except EvalError:
            err(f"{name}: {what} بردار عددی یا سلول رشته‌ها است")
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.size == 0:
            err(f"{name}: {what} بردار عددی یا سلول رشته‌ها است")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err(f"{name}: {what} حقیقی است")
            a = a.real
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            err(f"{name}: {what} متناهی باشد")
        flat = a.ravel(order="F") if a.shape[1] == 1 else a.ravel()
        return [float(x) for x in flat], "numeric"

    def fmt_order(classes, kind):
        if kind == "numeric":
            return np.array(classes, dtype=float).reshape(-1, 1)
        if kind == "string":
            return StringArray([[c] for c in classes])
        return CellArray([[c] for c in classes])

    def confusionmat(it, a):
        if len(a) < 2:
            err("confusionmat دو ورودی می‌خواهد: "
                "C = confusionmat(true, pred)")
        true_list, kind_t = label_list("confusionmat", a[0], "true")
        pred_list, kind_p = label_list("confusionmat", a[1], "pred")
        if len(true_list) != len(pred_list):
            err("confusionmat: true و pred هم‌درازا باشند")
        if (kind_t == "numeric") != (kind_p == "numeric"):
            err("confusionmat: نوع برچسب‌های true و pred یکی "
                "باشد (هر دو عددی یا هر دو رشته‌ای)")
        kind = kind_t if kind_t != "numeric" else "numeric"
        if kind_t == "cell" or kind_p == "cell":
            kind = "cell"
        classes = sorted(set(true_list) | set(pred_list))
        opts = name_value("confusionmat", list(a[2:]), ["Order"])
        if "Order" in opts:
            order_list, _ = label_list("confusionmat",
                                       opts["Order"], "Order")
            if sorted(order_list) != classes \
                    or len(order_list) != len(classes):
                err("confusionmat: Order جایگشتی از همهٔ "
                    "کلاس‌های موجود باشد")
            classes = order_list
        k = len(classes)
        index = {c: i for i, c in enumerate(classes)}
        C = np.zeros((k, k))
        for t, p_ in zip(true_list, pred_list):
            C[index[t], index[p_]] += 1
        n = C.sum()
        tp = np.diag(C)
        row = C.sum(axis=1)
        col = C.sum(axis=0)
        precision = np.where(col > 0, tp / np.where(col > 0, col, 1),
                             0.0)
        recall = np.where(row > 0, tp / np.where(row > 0, row, 1),
                          0.0)
        f1 = np.where(precision + recall > 0,
                      2 * precision * recall
                      / np.where(precision + recall > 0,
                                 precision + recall, 1),
                      0.0)
        accuracy = float(tp.sum() / n)
        # Cohen's kappa
        p_expected = float(np.sum(row * col) / n ** 2)
        kappa = (accuracy - p_expected) / (1.0 - p_expected) \
            if p_expected < 1 else float("nan")
        # Multiclass MCC (Gorodkin)
        s = n
        cov_ytyp = tp.sum() * s - float(np.sum(col * row))
        cov_ypyp = s ** 2 - float(np.sum(col ** 2))
        cov_ytyt = s ** 2 - float(np.sum(row ** 2))
        mcc = cov_ytyp / np.sqrt(cov_ypyp * cov_ytyt) \
            if cov_ypyp > 0 and cov_ytyt > 0 else float("nan")
        support = row
        info = StructArray(
            ["Accuracy", "Precision", "Recall", "F1",
             "MacroPrecision", "MacroRecall", "MacroF1",
             "WeightedF1", "BalancedAccuracy", "CohenKappa",
             "MatthewsCorrelation", "Support", "ClassNames"],
            [[{
                "Accuracy": num(accuracy),
                "Precision": precision.reshape(-1, 1),
                "Recall": recall.reshape(-1, 1),
                "F1": f1.reshape(-1, 1),
                "MacroPrecision": num(np.mean(precision)),
                "MacroRecall": num(np.mean(recall)),
                "MacroF1": num(np.mean(f1)),
                "WeightedF1": num(
                    float(np.sum(f1 * support) / n)),
                "BalancedAccuracy": num(np.mean(recall)),
                "CohenKappa": num(kappa),
                "MatthewsCorrelation": num(mcc),
                "Support": support.reshape(-1, 1),
                "ClassNames": fmt_order(classes, kind),
            }]])
        return multi_out(it, [C, fmt_order(classes, kind), info])

    return {"confusionmat": (
        confusionmat,
        "[C, order, info] = confusionmat(true, pred)\n"
        "ماتریس درهم‌ریختگی: سطر کلاس واقعی و ستون کلاس "
        "پیش‌بینی‌شده، order ترتیب کلاس‌ها (گزینهٔ Order "
        "جایگشت دلخواه می‌دهد). info دقت کلی Accuracy و برای هر "
        "کلاس Precision و Recall و F1 و میانگین‌های Macro و "
        "WeightedF1 و BalancedAccuracy و CohenKappa و "
        "MatthewsCorrelation و Support را دارد؛ تقسیم بر صفر "
        "صفر گزارش می‌شود.\n"
        "مثال: [C, order, info] = confusionmat([1;1;2;2;2], "
        "[1;2;2;2;1])",
        (-1, 3), "یادگیری ماشین")}
