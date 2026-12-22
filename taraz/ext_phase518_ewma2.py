"""Phase 518: EWMA chart with exact limits and Markov-chain ARL.

z_i = lambda*x_i + (1-lambda)*z_{i-1}, z_0 = mu0, with exact
time-varying limits mu0 +/- L*sigma*sqrt(lambda/(2-lambda) *
(1 - (1-lambda)^(2i))).  ARL0 and ARL at a chosen shift come from
the Lucas-Saccucci Markov-chain discretization (m = 101 states on
the steady-state limit interval, zero-state start z = mu0); for
lambda = 0.2, L = 2.86 it reproduces ARL0 ~ 370.
"""
import math

import numpy as np
from scipy import stats as _st


def _arl_ewma(lam, L, delta, m=101):
    """Zero-state ARL of standardized EWMA, shift delta (sigma units)."""
    h = L * math.sqrt(lam / (2.0 - lam))
    w = 2.0 * h / m
    mid = -h + (np.arange(m) + 0.5) * w
    # z' = (1-lam)*mid + lam*X, X ~ N(delta, 1):
    # P(z' < t) = Phi((t - (1-lam)*mid)/lam - delta)
    edges = -h + np.arange(m + 1) * w
    cdf = _st.norm.cdf((edges[None, :] - (1 - lam) * mid[:, None]) / lam
                       - delta)
    Q = np.diff(cdf, axis=1)
    try:
        arl = np.linalg.solve(np.eye(m) - Q, np.ones(m))
    except np.linalg.LinAlgError:
        return float("nan")
    return float(arl[m // 2])


def register(H):
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def ewma2(it, a):
        if len(a) < 3:
            raise EvalError(
                "ewma2 سه ورودی می‌خواهد: [tbl, info] = "
                "ewma2(x, mu0, sigma, 'Lambda', 0.2, 'L', 2.86)")
        data = H["as_array"](a[0])
        if isinstance(data, str):
            raise EvalError("ewma2: x باید بردار عددی باشد")
        data = np.asarray(data, dtype=float)
        if data.size == 0 or min(data.shape) != 1 or not np.all(
                np.isfinite(data)):
            raise EvalError("ewma2: x بردار متناهی ناتهی است")
        x = data.ravel()
        try:
            mu0 = float(H["scalar"](a[1]))
            sigma = float(H["scalar"](a[2]))
        except EvalError:
            raise EvalError("ewma2: mu0 و sigma اسکالرند") from None
        if not (math.isfinite(mu0) and math.isfinite(sigma)
                and sigma > 0):
            raise EvalError("ewma2: sigma مثبت و متناهی است")
        opts = H["name_value"]("ewma2", a[3:],
                               ["Lambda", "L", "Shift", "SteadyState"])
        def opt(name, default):
            if name not in opts:
                return default
            try:
                return float(H["scalar"](opts[name]))
            except EvalError:
                raise EvalError(
                    f"ewma2: گزینهٔ {name} اسکالر است") from None
        lam = opt("Lambda", 0.2)
        L = opt("L", 2.86)
        shift = opt("Shift", 1.0)
        steady = opt("SteadyState", 0.0)
        if not 0 < lam <= 1:
            raise EvalError("ewma2: Lambda میان 0 و 1 است")
        if not 0 < L < 10:
            raise EvalError("ewma2: L پهنای حدود به واحد سیگمای EWMA "
                            "و میان 0 و 10 است")
        if not math.isfinite(shift) or shift == 0:
            raise EvalError("ewma2: Shift جابه‌جایی ناصفر به واحد "
                            "سیگماست")
        if steady not in (0.0, 1.0):
            raise EvalError("ewma2: SteadyState صفر یا یک است")

        z = np.empty(x.size)
        prev = mu0
        for i, xi in enumerate(x):
            prev = lam * xi + (1 - lam) * prev
            z[i] = prev
        idx = np.arange(1, x.size + 1)
        var_factor = lam / (2 - lam)
        if steady:
            half = np.full(x.size,
                           L * sigma * math.sqrt(var_factor))
        else:
            half = L * sigma * np.sqrt(
                var_factor * (1 - (1 - lam) ** (2 * idx)))
        lcl, ucl = mu0 - half, mu0 + half
        sig = ((z < lcl) | (z > ucl)).astype(float)
        tbl = np.column_stack([x, z, lcl, ucl, sig])
        first = int(np.argmax(sig)) + 1 if sig.any() else 0
        fields = ["lambda", "L", "firstSignal", "signalCount",
                  "steadyLCL", "steadyUCL", "ARL0", "ARLShift", "shift"]
        row = {"lambda": num(lam), "L": num(L),
               "firstSignal": num(first),
               "signalCount": num(sig.sum()),
               "steadyLCL": num(mu0 - L * sigma * math.sqrt(var_factor)),
               "steadyUCL": num(mu0 + L * sigma * math.sqrt(var_factor)),
               "ARL0": num(_arl_ewma(lam, L, 0.0)),
               "ARLShift": num(_arl_ewma(lam, L, shift)),
               "shift": num(shift)}
        return multi_out(it, [tbl, StructArray(fields, [[row]])])

    return {"ewma2": (
        ewma2,
        "[tbl, info] = ewma2(x, mu0, sigma, 'Lambda', 0.2, 'L', 2.86, "
        "'Shift', 1, 'SteadyState', 0)\n"
        "نمودار EWMA: z_i = Lambda*x_i + (1-Lambda)*z_{i-1} با z_0 = mu0 "
        "و حدود دقیق زمان‌متغیر mu0 +/- L*sigma*sqrt(Lambda/(2-Lambda)*"
        "(1-(1-Lambda)^(2i)))؛ SteadyState=1 حدود پایا را از آغاز "
        "می‌نشاند. ستون‌های tbl برابر [x z LCL UCL signal] و info "
        "نخستین سیگنال، حدود پایا و ARL0 و ARL در جابه‌جایی Shift "
        "سیگما (زنجیرهٔ مارکوف Lucas-Saccucci؛ برای Lambda=0.2 و "
        "L=2.86 همان ARL0 نزدیک 370) را دارد.\n"
        "مثال: [tbl, info] = ewma2([10.1 9.9 10.2 11.1 11.3 11.2], "
        "10, 0.5)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
