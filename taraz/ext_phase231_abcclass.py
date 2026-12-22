"""Phase 231: ABC inventory classification (Pareto analysis)."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _vec(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"abcclass: {what} باید بردار عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"abcclass: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0:
            raise EvalError(f"abcclass: {what} باید بردار ناتهی باشد")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"abcclass: {what} نباید NaN یا Inf داشته باشد")
        return a.ravel()

    def abcclass(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "abcclass یک یا دو ورودی می‌خواهد: "
                "abcclass(values) یا abcclass(values, [tA tB])")
        values = _vec(a[0], "values (ارزش مصرف سالانهٔ هر قلم)")
        if np.any(values < 0):
            raise EvalError("abcclass: ارزش مصرف سالانه نمی‌تواند منفی باشد")
        total = float(values.sum())
        if total <= 0:
            raise EvalError(
                "abcclass: مجموع ارزش‌ها باید مثبت باشد؛ "
                "با همهٔ صفرها طبقه‌بندی معنا ندارد")
        thresholds = np.array([0.80, 0.95])
        if len(a) == 2:
            thresholds = _vec(a[1], "thresholds")
            if thresholds.size != 2:
                raise EvalError(
                    "abcclass: thresholds دقیقاً دو عدد است: [tA tB]")
            if not (0 < thresholds[0] < thresholds[1] <= 1):
                raise EvalError(
                    "abcclass: آستانه‌ها باید 0 < tA < tB <= 1 باشند")
        # Descending order; stable sort keeps original order on ties.
        order = np.argsort(-values, kind="stable")
        sorted_values = values[order]
        share = sorted_values / total
        cum = np.cumsum(share)
        cum_before = cum - share
        # An item belongs to A while the cumulative share *before* it is
        # still below tA, so the item that crosses the threshold is
        # included in the higher class (the usual Pareto convention).
        cls_sorted = np.where(cum_before < thresholds[0], 1.0,
                              np.where(cum_before < thresholds[1], 2.0, 3.0))
        cls = np.empty_like(cls_sorted)
        cls[order] = cls_sorted
        table = np.column_stack([
            order + 1.0, sorted_values, share, cum, cls_sorted])
        counts = np.array([[float(np.sum(cls == k)) for k in (1, 2, 3)]])
        value_share = np.array([[
            float(values[cls == k].sum() / total) for k in (1, 2, 3)]])
        fields = ["counts", "valueShare", "itemShare", "thresholds",
                  "total", "numItems"]
        summary = H["StructArray"](fields, [[{
            "counts": counts,
            "valueShare": value_share,
            "itemShare": counts / values.size,
            "thresholds": thresholds.reshape(1, 2),
            "total": np.array([[total]]),
            "numItems": np.array([[float(values.size)]]),
        }]])
        return H["multi_out"](it, [cls.reshape(1, -1), table, summary])

    help_text = (
        "[cls, table, summary] = abcclass(values)  یا  "
        "abcclass(values, [tA tB])\n"
        "طبقه‌بندی ABC موجودی بر پایهٔ ارزش مصرف سالانهٔ هر قلم: "
        "قلم‌ها نزولی مرتب می‌شوند و تا پیش از رسیدن سهم تجمعی به tA "
        "(پیش‌فرض 0.80) ردهٔ A=1، سپس تا tB (پیش‌فرض 0.95) ردهٔ B=2 و "
        "باقی C=3 است؛ قلمی که از آستانه می‌گذرد در ردهٔ بالاتر می‌ماند. "
        "cls ردهٔ هر قلم به ترتیب ورودی، table سطرهای مرتب‌شده با ستون‌های "
        "[شمارهٔ قلم، ارزش، سهم، سهم تجمعی، رده] و summary شمار و سهم "
        "ارزشی و شمارشی هر رده است.\n"
        "مثال: [cls, table, s] = abcclass([50 30 10 5 3 2])")
    return {"abcclass": (abcclass, help_text, (-1, 3),
                         "جعبه‌ابزار مهندسی صنایع")}
