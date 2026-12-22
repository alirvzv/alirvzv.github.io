"""Phase 418: johansen - Johansen cointegration rank test.

Reduced-rank regression for dY_t = Pi*y_{t-1} + sum Gamma_i dY_{t-i}
+ c + e_t (unrestricted constant, no trend).  Eigenvalues lambda_i
of |lambda*S11 - S10*S00^-1*S01| = 0 give the trace statistic
-T*sum_{i>r} log(1-lambda_i) and the max-eigenvalue statistic
-T*log(1-lambda_{r+1}).  Critical values are MacKinnon-Haug-
Michelis (1999) for this deterministic case, tabulated for
k-r = 1..5, so at most five series; p-values interpolate the
90/95/99% points on a logit scale.  Rank is chosen by the
sequential trace procedure at level Alpha.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    scalar = H["scalar"]
    StructArray = H["StructArray"]

    # MHM (1999) 90/95/99% critical values by d = k - r.
    TRACE_CV = {1: [2.7055, 3.8415, 6.6349],
                2: [13.4294, 15.4943, 19.9349],
                3: [27.0669, 29.7961, 35.4628],
                4: [44.4929, 47.8545, 54.6815],
                5: [65.8202, 69.8189, 77.8202]}
    MAX_CV = {1: [2.7055, 3.8415, 6.6349],
              2: [12.2971, 14.2639, 18.5200],
              3: [18.8928, 21.1314, 25.8650],
              4: [25.1236, 27.5843, 32.7172],
              5: [31.2379, 33.8777, 38.5252]}
    QUANT = [0.10, 0.05, 0.01]

    def err(msg):
        raise EvalError(msg)

    def num(x):
        return np.array([[float(x)]])

    def matrix(name, v):
        if text_of(v) is not None:
            err(f"{name}: داده ماتریس عددی T در k است، نه رشته")
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0:
            err(f"{name}: داده ماتریس عددی T در k است")
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                err(f"{name}: داده باید حقیقی باشد")
            arr = arr.real
        Y = arr.astype(float)
        if not np.all(np.isfinite(Y)):
            err(f"{name}: داده باید متناهی باشد")
        return Y

    def pvalue(stat, crits):
        ys = np.log(np.array(QUANT) / (1 - np.array(QUANT)))
        if stat <= crits[0]:
            slope = (ys[1] - ys[0]) / (crits[1] - crits[0])
            logit = ys[0] + slope * (stat - crits[0])
        elif stat >= crits[-1]:
            slope = (ys[-1] - ys[-2]) / (crits[-1] - crits[-2])
            logit = ys[-1] + slope * (stat - crits[-1])
        else:
            logit = float(np.interp(stat, crits, ys))
        p = 1.0 / (1.0 + math.exp(-max(min(logit, 30.0), -30.0)))
        return min(max(p, 1e-6), 0.9999)

    def johansen(it, a):
        if not a:
            err("johansen یک ورودی می‌خواهد: [rank, p, stat, info] "
                "= johansen(Y)")
        Y = matrix("johansen", a[0])
        T, k = Y.shape
        if k < 2:
            err("johansen: دست‌کم دو سری لازم است (ستون‌های Y)")
        if k > 5:
            err("johansen: جدول مقادیر بحرانی تا پنج سری است")
        if T < 30:
            err("johansen: دست‌کم 30 مشاهده لازم است")
        if np.any(Y.std(axis=0) == 0):
            err("johansen: ستون ثابت در Y هست")
        opts = name_value("johansen", list(a[1:]), ["Lags", "Alpha"])
        lags = 1
        if "Lags" in opts:
            try:
                lf = float(scalar(opts["Lags"]))
            except EvalError:
                err("johansen: Lags مرتبهٔ VAR، عدد صحیح مثبت است")
            if lf != int(lf) or lf < 1 or lf > T // 10:
                err("johansen: Lags مرتبهٔ VAR، عدد صحیح مثبت و "
                    "کوچک نسبت به T است")
            lags = int(lf)
        alpha = 0.05
        if "Alpha" in opts:
            try:
                alpha = float(scalar(opts["Alpha"]))
            except EvalError:
                err("johansen: Alpha عددی میان 0 و 1 است")
            if not 0 < alpha < 1:
                err("johansen: Alpha عددی میان 0 و 1 است")
        dY = np.diff(Y, axis=0)
        # Rows t = lags .. T-1 (0-based on dY index lags-1 ..).
        dep = dY[lags - 1:]
        level = Y[lags - 1:T - 1]
        nobs = len(dep)
        cols = [np.ones((nobs, 1))]
        for i in range(1, lags):
            cols.append(dY[lags - 1 - i:T - 1 - i])
        Z = np.column_stack(cols)

        def resid_of(M):
            coef, *_ = np.linalg.lstsq(Z, M, rcond=None)
            return M - Z @ coef

        R0 = resid_of(dep)
        R1 = resid_of(level)
        S00 = R0.T @ R0 / nobs
        S11 = R1.T @ R1 / nobs
        S01 = R0.T @ R1 / nobs
        try:
            M = np.linalg.solve(S11, S01.T @ np.linalg.solve(S00, S01))
        except np.linalg.LinAlgError:
            err("johansen: ماتریس‌های گشتاور تکین‌اند؛ سری‌ها "
                "هم‌خطی کامل دارند")
        evals, evecs = np.linalg.eig(M)
        order = np.argsort(-evals.real)
        lam = np.clip(evals.real[order], 0.0, 1.0 - 1e-12)
        beta_all = evecs.real[:, order]
        # Normalise beta' S11 beta = I, then first element to 1.
        for j in range(k):
            scale = math.sqrt(max(beta_all[:, j] @ S11
                                  @ beta_all[:, j], 1e-300))
            beta_all[:, j] /= scale
        trace = np.array([-nobs * np.sum(np.log(1 - lam[r:]))
                          for r in range(k)])
        maxeig = -nobs * np.log(1 - lam)
        trace_cv = np.array([TRACE_CV[k - r] for r in range(k)])
        max_cv = np.array([MAX_CV[k - r] for r in range(k)])
        trace_p = np.array([pvalue(trace[r], trace_cv[r])
                            for r in range(k)])
        max_p = np.array([pvalue(maxeig[r], max_cv[r])
                          for r in range(k)])
        rank = k
        for r in range(k):
            if trace_p[r] >= alpha:
                rank = r
                break
        if rank > 0:
            beta = beta_all[:, :rank].copy()
            alpha_m = S01 @ beta
            for j in range(rank):
                if abs(beta[0, j]) > 1e-10:
                    alpha_m[:, j] *= beta[0, j]
                    beta[:, j] /= beta[0, j]
            Pi = alpha_m @ beta.T
        else:
            beta = np.zeros((k, 0))
            alpha_m = np.zeros((k, 0))
            Pi = np.zeros((k, k))
        info = StructArray(
            ["eigenvalues", "traceStat", "traceCrit", "traceP",
             "maxEigStat", "maxEigCrit", "maxEigP", "beta", "alpha",
             "Pi", "lags", "nobs", "alphaLevel"],
            [[{"eigenvalues": lam.reshape(-1, 1),
               "traceStat": trace.reshape(-1, 1),
               "traceCrit": trace_cv,
               "traceP": trace_p.reshape(-1, 1),
               "maxEigStat": maxeig.reshape(-1, 1),
               "maxEigCrit": max_cv,
               "maxEigP": max_p.reshape(-1, 1),
               "beta": beta, "alpha": alpha_m, "Pi": Pi,
               "lags": num(lags), "nobs": num(nobs),
               "alphaLevel": num(alpha)}]])
        return multi_out(it, [num(rank), trace_p.reshape(-1, 1),
                              trace.reshape(-1, 1), info])

    return {"johansen": (
        johansen,
        "[rank, p, stat, info] = johansen(Y, 'Lags', 2)\n"
        "آزمون هم‌انباشتگی یوهانسن برای ماتریس T در k سری I(1) "
        "(k میان 2 و 5) با ثابت نامقید و بی‌روند: rank مرتبهٔ "
        "هم‌انباشتگی برگزیده با روش ترتیبی آمارهٔ اثر (trace) در "
        "سطح Alpha است و p و stat بردارهای همان آماره برای "
        "r=0..k-1 اند. Lags مرتبهٔ VAR در سطح است (پیش‌فرض 1). "
        "info شامل مقادیر ویژه، آماره و مقادیر بحرانی trace و "
        "max-eigenvalue (MacKinnon-Haug-Michelis) و بردارهای "
        "هم‌انباشتگی beta (نرمال‌شده با عنصر نخست 1) و بارهای "
        "تعدیل alpha و Pi=alpha*beta' برای رتبهٔ برگزیده است.\n"
        "مثال: t = (1:200)'; x = cumsum(sin(t)); "
        "[rank, p, stat, info] = johansen([x x + sin(3*t)])",
        (-1, 4), "مالی و اقتصادسنجی")}
