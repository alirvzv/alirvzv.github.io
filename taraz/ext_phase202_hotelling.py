"""Phase 202: Hotelling T-squared multivariate quality control."""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _matrix(v, what):
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or np.iscomplexobj(a):
            raise EvalError(f"hotelling: {what} باید ماتریس عددی حقیقی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(
                f"hotelling: {what} باید ماتریس دوبعدی متناهی و ناتهی باشد")
        return a

    def hotelling(it, a):
        if len(a) < 1:
            raise EvalError(
                "hotelling دست‌کم یک ورودی می‌خواهد: "
                "[t2, ucl, signal] = hotelling(X)")
        from scipy import stats
        X = _matrix(a[0], "X")
        m, p = X.shape
        opts = H["name_value"](
            "hotelling", a[1:], ["Phase", "Alpha", "Mu", "Sigma", "RefN"])
        phase = 1
        if "Phase" in opts:
            pv = _matrix(opts["Phase"], "Phase")
            if pv.size != 1 or pv.ravel()[0] not in (1.0, 2.0):
                raise EvalError("hotelling: Phase باید 1 یا 2 باشد")
            phase = int(pv.ravel()[0])
        alpha = 0.0027
        if "Alpha" in opts:
            av = _matrix(opts["Alpha"], "Alpha")
            if av.size != 1:
                raise EvalError("hotelling: Alpha باید اسکالر باشد")
            alpha = float(av.ravel()[0])
            if not 0.0 < alpha < 1.0:
                raise EvalError("hotelling: Alpha باید میان 0 و 1 باشد")
        if phase == 1:
            if "Mu" in opts or "Sigma" in opts or "RefN" in opts:
                raise EvalError(
                    "hotelling: در فاز یک Mu و Sigma و RefN داده نمی‌شود؛ "
                    "از خود نمونه برآورد می‌شوند")
            if m <= p:
                raise EvalError(
                    "hotelling: در فاز یک شمار مشاهدات باید از شمار "
                    "متغیرها بیشتر باشد")
            mu = X.mean(axis=0)
            sigma = np.cov(X, rowvar=False, ddof=1).reshape(p, p)
            # Exact phase-I limit from the beta distribution.
            ucl = ((m - 1) ** 2 / m) * stats.beta.ppf(
                1 - alpha, p / 2.0, (m - p - 1) / 2.0) \
                if m - p - 1 > 0 else math.inf
            if not math.isfinite(ucl):
                raise EvalError(
                    "hotelling: برای حد فاز یک دست‌کم p+2 مشاهده لازم است")
            ref_n = m
        else:
            if "Mu" not in opts or "Sigma" not in opts:
                raise EvalError(
                    "hotelling: فاز دو Mu و Sigma مرجع می‌خواهد: "
                    "hotelling(X, 'Phase', 2, 'Mu', mu, 'Sigma', S)")
            mu = _matrix(opts["Mu"], "Mu").ravel()
            if mu.size != p:
                raise EvalError("hotelling: طول Mu باید برابر شمار متغیرها باشد")
            sigma = _matrix(opts["Sigma"], "Sigma")
            if sigma.shape != (p, p):
                raise EvalError("hotelling: Sigma باید مربعی p در p باشد")
            if not np.allclose(sigma, sigma.T, rtol=1e-9, atol=1e-12):
                raise EvalError("hotelling: Sigma باید متقارن باشد")
            ref_n = 0
            if "RefN" in opts:
                rv = _matrix(opts["RefN"], "RefN")
                if rv.size != 1 or rv.ravel()[0] != int(rv.ravel()[0]) \
                        or rv.ravel()[0] <= p:
                    raise EvalError(
                        "hotelling: RefN شمار نمونهٔ مرجع و بزرگ‌تر از p است")
                ref_n = int(rv.ravel()[0])
                # Estimated parameters: F-based phase-II limit.
                ucl = (p * (ref_n + 1) * (ref_n - 1)
                       / (ref_n * (ref_n - p))) * stats.f.ppf(
                           1 - alpha, p, ref_n - p)
            else:
                # Known parameters: chi-square limit.
                ucl = float(stats.chi2.ppf(1 - alpha, p))
        try:
            chol = np.linalg.cholesky(sigma)
        except np.linalg.LinAlgError:
            raise EvalError(
                "hotelling: ماتریس کوواریانس مثبت‌معین نیست "
                "(تکین یا نامعتبر)") from None
        # T2 via the Cholesky factor: ||L^{-1}(x-mu)||^2, no inverse.
        diff = (X - mu).T
        solved = np.linalg.solve(chol, diff)
        t2 = np.sum(solved ** 2, axis=0).reshape(-1, 1)
        signal = (t2 > ucl)
        info = H["StructArray"](
            ["phase", "alpha", "ucl", "mu", "sigma", "refN", "nSignal"],
            [[{"phase": np.array([[float(phase)]]),
               "alpha": np.array([[alpha]]),
               "ucl": np.array([[float(ucl)]]),
               "mu": mu.reshape(1, -1),
               "sigma": sigma,
               "refN": np.array([[float(ref_n)]]),
               "nSignal": np.array([[float(signal.sum())]])}]])
        return H["multi_out"](it, [
            t2, np.array([[float(ucl)]]), signal, info])

    help_text = (
        "[t2, ucl, signal, info] = hotelling(X, 'Phase', 1, 'Alpha', 0.0027)\n"
        "نمودار کنترل چندمتغیرهٔ T² هتلینگ: هر سطر X یک مشاهدهٔ pمتغیره است. "
        "فاز یک میانگین و کوواریانس را از خود نمونه می‌گیرد و حد بالا دقیقِ بتا دارد؛ "
        "فاز دو با 'Mu' و 'Sigma' مرجع کار می‌کند و حدش کای‌دو است، یا با 'RefN' "
        "(حجم نمونهٔ مرجعِ برآورد پارامترها) حد F می‌گیرد. signal سطرهای بیرون از حد را "
        "نشان می‌دهد و info پارامترهای به‌کاررفته را نگه می‌دارد.\n"
        "مثال: [t2, ucl, signal] = hotelling([0 0; 2 0; 0 2; 2 2], 'Alpha', 0.05);")
    return {"hotelling": (hotelling, help_text, (-1, 4),
                          "جعبه‌ابزار مهندسی صنایع")}
