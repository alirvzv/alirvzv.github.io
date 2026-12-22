"""Phase 430: spectralgranger - Geweke spectral Granger causality.

Fits a bivariate VAR(p) (order fixed or AIC-selected) to [x, y]
and decomposes Granger causality by frequency (Geweke 1982):
with transfer matrix H(f) = (I - sum A_j e^{-2 pi i f j})^{-1}
and innovation covariance Sigma, S(f) = H Sigma H* and
  f_{x->y}(f) = log( S_yy(f) / (S_yy(f)
      - (Sigma_xx - Sigma_xy^2/Sigma_yy) |H_yx(f)|^2 ) ),
and symmetrically for y->x.  The frequency average of f equals
the time-domain log variance ratio, which is also reported with
the usual F-test p-values from restricted VARs.  Coherence
|S_xy|^2/(S_xx S_yy) comes along in info.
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

    def err(msg):
        raise EvalError(msg)

    def num(x):
        return np.array([[float(x)]])

    def series(name, v):
        if text_of(v) is not None:
            err(f"spectralgranger: {name} بردار عددی است، نه رشته")
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0 or min(arr.shape) != 1:
            err(f"spectralgranger: {name} بردار ناتهی است")
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                err(f"spectralgranger: {name} باید حقیقی باشد")
            arr = arr.real
        y = arr.ravel().astype(float)
        if not np.all(np.isfinite(y)):
            err(f"spectralgranger: {name} باید متناهی باشد")
        return y

    def var_fit(Y, p):
        T, k = Y.shape
        dep = Y[p:]
        cols = [np.ones((T - p, 1))]
        for j in range(1, p + 1):
            cols.append(Y[p - j:T - j])
        X = np.column_stack(cols)
        coef, *_ = np.linalg.lstsq(X, dep, rcond=None)
        resid = dep - X @ coef
        return coef, resid

    def spectralgranger(it, a):
        if len(a) < 2:
            err("spectralgranger دو ورودی می‌خواهد: [g, info] = "
                "spectralgranger(x, y)")
        x = series("x", a[0])
        y = series("y", a[1])
        if len(x) != len(y):
            err("spectralgranger: x و y هم‌طول باید باشند")
        n = len(x)
        if n < 50:
            err("spectralgranger: دست‌کم 50 مشاهده لازم است")
        if x.std() == 0 or y.std() == 0:
            err("spectralgranger: سری ثابت در ورودی هست")
        opts = name_value("spectralgranger", list(a[2:]),
                          ["Order", "NFreq"])
        nfreq = 129
        if "NFreq" in opts:
            try:
                nf = float(scalar(opts["NFreq"]))
            except EvalError:
                err("spectralgranger: NFreq عدد صحیح دست‌کم 8 است")
            if nf != int(nf) or nf < 8:
                err("spectralgranger: NFreq عدد صحیح دست‌کم 8 است")
            nfreq = int(nf)
        Y = np.column_stack([x, y])
        order = None
        if "Order" in opts:
            ov = opts["Order"]
            ot = text_of(ov)
            if ot is not None:
                if ot.strip().lower() not in ("aic", "bic"):
                    err("spectralgranger: Order عدد صحیح مثبت یا "
                        "'AIC' و 'BIC' است")
                crit = ot.strip().lower()
                maxp = min(10, n // 20)
                best = None
                for p in range(1, maxp + 1):
                    _, resid = var_fit(Y, p)
                    T = len(resid)
                    sigma = resid.T @ resid / T
                    sign, logdet = np.linalg.slogdet(sigma)
                    if sign <= 0:
                        continue
                    kpar = 2 * (2 * p + 1)
                    score = T * logdet + (2 * kpar if crit == "aic"
                                          else kpar * math.log(T))
                    if best is None or score < best[0]:
                        best = (score, p)
                order = best[1]
            else:
                try:
                    of = float(scalar(ov))
                except EvalError:
                    err("spectralgranger: Order عدد صحیح مثبت یا "
                        "'AIC' و 'BIC' است")
                if of != int(of) or of < 1 or of > n // 10:
                    err("spectralgranger: Order عدد صحیح مثبت و "
                        "کوچک نسبت به طول سری است")
                order = int(of)
        if order is None:
            order = 2
        p = order
        coef, resid = var_fit(Y, p)
        T = len(resid)
        Sigma = resid.T @ resid / T
        # A_j matrices: coef rows [const; x lags...; y lags...]
        # in blocks per lag: rows 1+2(j-1) .. 2+2(j-1).
        A = []
        for j in range(p):
            block = coef[1 + 2 * j:3 + 2 * j, :]
            A.append(block.T.copy())   # dep = A_j @ Y_{t-j}
        freqs = np.linspace(0.0, 0.5, nfreq)
        fx2y = np.empty(nfreq)
        fy2x = np.empty(nfreq)
        coherence = np.empty(nfreq)
        sxx_, syy_, sxy_ = Sigma[0, 0], Sigma[1, 1], Sigma[0, 1]
        for i, f in enumerate(freqs):
            M = np.eye(2, dtype=complex)
            for j in range(p):
                M = M - A[j] * np.exp(-2j * math.pi * f * (j + 1))
            Hm = np.linalg.inv(M)
            S = Hm @ Sigma @ Hm.conj().T
            denom_y = S[1, 1].real - (sxx_ - sxy_ ** 2 / syy_) \
                * abs(Hm[1, 0]) ** 2
            denom_x = S[0, 0].real - (syy_ - sxy_ ** 2 / sxx_) \
                * abs(Hm[0, 1]) ** 2
            fx2y[i] = math.log(max(S[1, 1].real
                                   / max(denom_y, 1e-300), 1.0))
            fy2x[i] = math.log(max(S[0, 0].real
                                   / max(denom_x, 1e-300), 1.0))
            coherence[i] = abs(S[0, 1]) ** 2 \
                / max(S[0, 0].real * S[1, 1].real, 1e-300)
        # Time-domain Granger: restricted univariate AR(p) vs VAR.
        from scipy.stats import f as f_dist

        def granger(src, dst):
            # dst ~ const + own lags (+ src lags when full).
            dep = Y[p:, dst]
            cols_r = [np.ones(T)] + [Y[p - j:n - j, dst]
                                     for j in range(1, p + 1)]
            Xr = np.column_stack(cols_r)
            coef_r, *_ = np.linalg.lstsq(Xr, dep, rcond=None)
            rss_r = float(np.sum((dep - Xr @ coef_r) ** 2))
            rss_f = float(np.sum(resid[:, dst] ** 2))
            dof = T - (2 * p + 1)
            Fstat = ((rss_r - rss_f) / p) / (rss_f / dof) \
                if rss_f > 0 else np.inf
            pval = float(f_dist.sf(max(Fstat, 0.0), p, dof))
            log_ratio = math.log(rss_r / rss_f) if rss_f > 0 \
                else np.inf
            return log_ratio, Fstat, pval

        g_x2y, F_x2y, p_x2y = granger(0, 1)
        g_y2x, F_y2x, p_y2x = granger(1, 0)
        info = StructArray(
            ["freq", "specX2Y", "specY2X", "coherence", "order",
             "fStatX2Y", "pX2Y", "fStatY2X", "pY2X", "residCov",
             "nobs"],
            [[{"freq": freqs.reshape(-1, 1),
               "specX2Y": fx2y.reshape(-1, 1),
               "specY2X": fy2x.reshape(-1, 1),
               "coherence": coherence.reshape(-1, 1),
               "order": num(p), "fStatX2Y": num(F_x2y),
               "pX2Y": num(p_x2y), "fStatY2X": num(F_y2x),
               "pY2X": num(p_y2x), "residCov": Sigma,
               "nobs": num(T)}]])
        return multi_out(it, [np.array([[g_x2y], [g_y2x]]), info])

    return {"spectralgranger": (
        spectralgranger,
        "[g, info] = spectralgranger(x, y, 'Order', 'AIC')\n"
        "علیت گرنجر طیفی گویک میان دو سری: VAR دومتغیره با "
        "مرتبهٔ Order (عدد یا گزینش 'AIC'/'BIC'، پیش‌فرض 2) "
        "برازش و علیت در هر فرکانس تجزیه می‌شود؛ g بردار "
        "[x به y؛ y به x] نسبت لگاریتمی واریانس در حوزهٔ زمان "
        "است و info منحنی‌های specX2Y و specY2X روی فرکانس‌های "
        "0 تا 0.5 چرخه، همدوسی (coherence) و آمارهٔ F و p هر "
        "جهت را دارد. میانگین فرکانسی منحنی طیفی همان g است، "
        "پس قلهٔ منحنی می‌گوید علیت در کدام باند فرکانسی است.\n"
        "مثال: t = (1:300)'; x = sin(2*pi*t/20) + 0.2*sin(31*t); "
        "[g, info] = spectralgranger(x, sin(2*pi*(t-2)/20) + "
        "0.3*sin(7*t))",
        (-1, 2), "مالی و اقتصادسنجی")}
