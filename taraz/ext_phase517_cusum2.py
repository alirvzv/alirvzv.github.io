"""Phase 517: tabular CUSUM with V-mask parameters and ARL (cusum2).

Two-sided tabular (decision-interval) CUSUM on standardized
observations z = (x - mu0)/sigma:
    C+ = max(0, C+ + z - k),   C- = min(0, C- + z + k),
signal when C+ > h or C- < -h.  ARL0 and ARL at a chosen shift are
computed by the Brook-Evans Markov-chain discretization of the
one-sided CUSUM (m = 80 states), combined for the two-sided chart by
1/ARL = 1/ARL+ + 1/ARL- (the standard approximation; for k = 0.5,
h = 5 it reproduces the tabulated ARL0 ~ 465 and ARL(1 sigma) ~ 10.4).
V-mask geometry is reported for equal axis scaling (one sample =
one sigma): slope k*sigma per sample, lead distance h/k samples,
half-angle atan(k).
"""
import math

import numpy as np
from scipy import stats as _st


def _arl_one_sided(k, h, delta, m=80):
    """ARL of one-sided CUSUM max(0, C + Z - k), Z ~ N(delta, 1),
    signalling above h, by Markov-chain discretization."""
    w = h / m
    # State i represents C in [i*w, (i+1)*w); use midpoints, with the
    # first state pinned at 0 (the reflecting barrier mass).
    mid = (np.arange(m) + 0.5) * w
    mid[0] = 0.0
    # C' = max(0, mid + Z - k); P(C' < t) = Phi(t - mid + k - delta)
    # for t > 0, and the atom at 0 is Phi(-mid + k - delta).
    edges = np.arange(m + 1) * w
    cdf = _st.norm.cdf(edges[None, :] - mid[:, None] + k - delta)
    Q = np.diff(cdf, axis=1)
    Q[:, 0] = cdf[:, 1]  # everything below w, atom at 0 included
    A = np.eye(m) - Q
    try:
        arl = np.linalg.solve(A, np.ones(m))
    except np.linalg.LinAlgError:
        return float("nan")
    return float(arl[0])


def register(H):
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def cusum2(it, a):
        if len(a) < 3:
            raise EvalError(
                "cusum2 سه ورودی می‌خواهد: [tbl, info] = "
                "cusum2(x, mu0, sigma, 'k', 0.5, 'h', 5)")
        data = H["as_array"](a[0])
        if isinstance(data, str):
            raise EvalError("cusum2: x باید بردار عددی باشد")
        data = np.asarray(data, dtype=float)
        if data.size == 0 or min(data.shape) != 1 or not np.all(
                np.isfinite(data)):
            raise EvalError("cusum2: x بردار متناهی ناتهی است")
        x = data.ravel()
        try:
            mu0 = float(H["scalar"](a[1]))
            sigma = float(H["scalar"](a[2]))
        except EvalError:
            raise EvalError(
                "cusum2: mu0 و sigma اسکالرند") from None
        if not (math.isfinite(mu0) and math.isfinite(sigma)
                and sigma > 0):
            raise EvalError("cusum2: sigma مثبت و متناهی است")
        opts = H["name_value"]("cusum2", a[3:],
                               ["k", "h", "Shift", "HeadStart"])
        def opt(name, default):
            if name not in opts:
                return default
            try:
                return float(H["scalar"](opts[name]))
            except EvalError:
                raise EvalError(
                    f"cusum2: گزینهٔ {name} اسکالر است") from None
        k = opt("k", 0.5)
        h = opt("h", 5.0)
        shift = opt("Shift", 1.0)
        head = opt("HeadStart", 0.0)
        if not 0 < k < 5:
            raise EvalError("cusum2: k (مقدار مرجع، واحد سیگما) "
                            "میان 0 و 5 است")
        if not 0 < h < 50:
            raise EvalError("cusum2: h (بازهٔ تصمیم، واحد سیگما) "
                            "میان 0 و 50 است")
        if not math.isfinite(shift) or shift == 0:
            raise EvalError("cusum2: Shift جابه‌جایی ناصفر به واحد "
                            "سیگماست")
        if not 0 <= head < 1:
            raise EvalError("cusum2: HeadStart کسر FIR میان 0 و 1 است")

        z = (x - mu0) / sigma
        cp = np.empty(x.size)
        cm = np.empty(x.size)
        up = head * h
        dn = -head * h
        for i, zi in enumerate(z):
            up = max(0.0, up + zi - k)
            dn = min(0.0, dn + zi + k)
            cp[i], cm[i] = up, dn
        sig = ((cp > h) | (cm < -h)).astype(float)
        tbl = np.column_stack([x, z, cp, cm, sig])
        first = int(np.argmax(sig)) + 1 if sig.any() else 0
        arl0_one = _arl_one_sided(k, h, 0.0)
        arl0 = arl0_one / 2.0
        arl_shift = 1.0 / (1.0 / _arl_one_sided(k, h, shift)
                           + 1.0 / _arl_one_sided(k, h, -shift))
        fields = ["k", "h", "firstSignal", "signalCount", "maxCplus",
                  "minCminus", "ARL0", "ARLShift", "shift",
                  "maskSlope", "maskLeadSamples", "maskHalfAngleDeg",
                  "decisionInterval"]
        row = {"k": num(k), "h": num(h), "firstSignal": num(first),
               "signalCount": num(sig.sum()), "maxCplus": num(cp.max()),
               "minCminus": num(cm.min()), "ARL0": num(arl0),
               "ARLShift": num(arl_shift), "shift": num(shift),
               "maskSlope": num(k * sigma),
               "maskLeadSamples": num(h / k),
               "maskHalfAngleDeg": num(math.degrees(math.atan(k))),
               "decisionInterval": num(h * sigma)}
        return multi_out(it, [tbl, StructArray(fields, [[row]])])

    return {"cusum2": (
        cusum2,
        "[tbl, info] = cusum2(x, mu0, sigma, 'k', 0.5, 'h', 5, "
        "'Shift', 1, 'HeadStart', 0)\n"
        "کوسوم جدولی دوسویه روی z = (x-mu0)/sigma: ستون‌های tbl برابر "
        "[x z Cplus Cminus signal] با Cplus = max(0, Cplus+z-k) و "
        "Cminus = min(0, Cminus+z+k) و سیگنال هنگام گذشتن از h. "
        "HeadStart کسر FIR آغاز سریع است. info نخستین سیگنال، ARL0 و "
        "ARL در جابه‌جایی Shift سیگما (زنجیرهٔ مارکوف Brook-Evans؛ "
        "برای k=0.5 و h=5 همان 465 و 10.4 جدولی) و پارامترهای V-mask "
        "(شیب k*sigma، فاصلهٔ پیش‌روی h/k نمونه و نیم‌زاویهٔ atan(k) "
        "در مقیاس برابر محورها) را دارد.\n"
        "مثال: [tbl, info] = cusum2([10.1 9.9 10.2 11.1 11.3 11.2 "
        "11.4], 10, 0.5)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
