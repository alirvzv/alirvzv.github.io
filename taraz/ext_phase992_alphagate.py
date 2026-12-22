"""Phase 992: alpha release gate (alphagate).

Eight measured metrics are judged against eight thresholds with
fixed directions: pass rates and coverage must reach their floor,
open defects, performance regression and crash rate must stay
under their ceiling.  GO requires every gate; the score is the
plain fraction of gates passed, never rounded up to a pass.
"""

_GATES = [
    ("testPassPct", "نرخ قبولی تست", 98.0, "min", 100.0),
    ("coveragePct", "پوشش کد", 80.0, "min", 100.0),
    ("docCoveragePct", "پوشش مستندات", 90.0, "min", 100.0),
    ("openCritical", "اشکال بحرانی باز", 0.0, "max", None),
    ("openHigh", "اشکال مهم باز", 2.0, "max", None),
    ("compatPct", "سازگاری متلب", 95.0, "min", 100.0),
    ("perfRegressionPct", "پس‌رفت کارایی", 5.0, "max", 100.0),
    ("crashRatePct", "نرخ کرش", 0.1, "max", 100.0),
]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def vector(value, label):
        if H["text_of"](value) is not None:
            raise EvalError(f"alphagate: {label} بردار عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            raise EvalError(f"alphagate: {label} حقیقی است")
        v = np.asarray(arr, dtype=float).ravel()
        if v.size != len(_GATES) or not np.all(np.isfinite(v)):
            raise EvalError(
                "alphagate: هشت سنجه لازم است: [testPassPct "
                "coveragePct docCoveragePct openCritical openHigh "
                "compatPct perfRegressionPct crashRatePct]")
        return v

    def alphagate(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "alphagate یک یا دو ورودی می‌خواهد: "
                "[verdict, info] = alphagate(metrics, thresholds)")
        metrics = vector(a[0], "metrics")
        thresholds = np.array([g[2] for g in _GATES], dtype=float)
        if len(a) == 2:
            thresholds = vector(a[1], "thresholds")
        for i, (key, label, _d, _dir, cap) in enumerate(_GATES):
            if metrics[i] < 0 or (cap is not None
                                  and metrics[i] > cap):
                raise EvalError(
                    f"alphagate: {key} ({label}) بیرون از بازهٔ "
                    "رواست")
            if key in ("openCritical", "openHigh") and \
                    metrics[i] != round(metrics[i]):
                raise EvalError(
                    f"alphagate: {key} شمار صحیح است")
            if thresholds[i] < 0 or (cap is not None
                                     and thresholds[i] > cap):
                raise EvalError(
                    f"alphagate: آستانهٔ {key} بیرون از بازهٔ رواست")
        margins = np.empty(len(_GATES))
        passed, failed = [], []
        for i, (key, _label, _d, direction, _cap) in \
                enumerate(_GATES):
            if direction == "min":
                margins[i] = metrics[i] - thresholds[i]
            else:
                margins[i] = thresholds[i] - metrics[i]
            (passed if margins[i] >= 0 else failed).append(key)
        go = not failed
        score = 100.0 * len(passed) / len(_GATES)
        fields = ["go", "score", "passed", "failed", "margins",
                  "thresholds", "nPassed", "nTotal"]
        row = {
            "go": num(1 if go else 0), "score": num(score),
            "passed": CellArray([[p] for p in passed]),
            "failed": CellArray([[f] for f in failed]),
            "margins": margins.reshape(1, -1),
            "thresholds": thresholds.reshape(1, -1),
            "nPassed": num(len(passed)),
            "nTotal": num(len(_GATES)),
        }
        return multi_out(it, ["GO" if go else "NO-GO",
                              StructArray(fields, [[row]])])

    return {
        "alphagate": (
            alphagate,
            "[verdict, info] = alphagate(metrics, thresholds)\n"
            "دروازهٔ انتشار آلفا: هشت سنجهٔ [testPassPct, "
            "coveragePct, docCoveragePct, openCritical, openHigh, "
            "compatPct, perfRegressionPct, crashRatePct] با "
            "آستانه‌های پیش‌فرض [98, 80, 90, 0, 2, 95, 5, 0.1] "
            "سنجیده می‌شوند؛ نرخ‌ها کف و اشکال‌ها و پس‌رفت و کرش "
            "سقف دارند. حکم GO فقط وقتی است که هر هشت دروازه "
            "بگذرند و امتیاز سهم سادهٔ دروازه‌های گذشته است.\n"
            "مثال: [verdict, info] = alphagate([100 85 95 0 1 97 2 0.05])",
            (-1, 2), "ابزار توسعه"),
    }
