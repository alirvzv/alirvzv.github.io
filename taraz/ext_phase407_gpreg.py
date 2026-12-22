"""Phase 407: gpReg - Gaussian process regression.

Squared-exponential (RBF) kernel with a single length scale,
signal variance and noise variance.  Hyperparameters maximise the
exact log marginal likelihood (multi-start L-BFGS-B on log
hyperparameters, Cholesky-based), unless the user fixes them.
Prediction is the exact GP posterior at the test inputs; sd is the
latent-function posterior standard deviation (noise excluded,
reported separately in info).  Inputs are centred/scaled per
column internally only through the caller's data: no hidden
standardisation, so lengthScale is in input units.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what):
        try:
            a = as_array(v)
        except EvalError:
            raise EvalError(f"gpReg: {what} ماتریس عددی است") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0 \
                or np.iscomplexobj(a):
            raise EvalError(
                f"gpReg: {what} ماتریس عددی حقیقی ناتهی است")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"gpReg: {what} باید متناهی باشد")
        return a

    def gpreg(it, a):
        if not 3 <= len(a) <= 4:
            raise EvalError(
                "gpReg سه یا چهار ورودی می‌خواهد: [mu, sd, info] = "
                "gpReg(X, y, Xtest [, hyper]) که hyper = "
                "[lengthScale signalVar noiseVar] است")
        X = mat(a[0], "X")
        yv = mat(a[1], "y")
        if min(yv.shape) != 1:
            raise EvalError("gpReg: y بردار پاسخ است")
        y = yv.ravel()
        n, d = X.shape
        if len(y) != n:
            raise EvalError("gpReg: شمار سطرهای X و طول y برابر نیست")
        if n < 3:
            raise EvalError("gpReg: دست‌کم سه مشاهده لازم است")
        Xtest = mat(a[2], "Xtest")
        if Xtest.shape[1] != d:
            raise EvalError("gpReg: Xtest همان شمار ستون X را دارد")
        fixed = None
        if len(a) == 4:
            hv = mat(a[3], "hyper").ravel()
            if len(hv) != 3 or np.any(hv <= 0):
                raise EvalError(
                    "gpReg: hyper = [lengthScale signalVar "
                    "noiseVar] با هر سه مثبت است")
            fixed = hv

        y_mean = float(y.mean())
        yc = y - y_mean

        def kernel(A, B, ls, sf2):
            # Squared distances via the norm identity.
            a2 = np.sum(A ** 2, axis=1)[:, None]
            b2 = np.sum(B ** 2, axis=1)[None, :]
            dist2 = np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)
            return sf2 * np.exp(-0.5 * dist2 / (ls * ls))

        def neg_log_marglik(log_h):
            ls, sf2, sn2 = np.exp(log_h)
            K = kernel(X, X, ls, sf2) + (sn2 + 1e-10) * np.eye(n)
            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                return 1e100
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, yc))
            return float(0.5 * yc @ alpha
                         + np.sum(np.log(np.diag(L)))
                         + 0.5 * n * math.log(2 * math.pi))

        if fixed is not None:
            ls, sf2, sn2 = (float(fixed[0]), float(fixed[1]),
                            float(fixed[2]))
        else:
            from scipy.optimize import minimize
            spread = float(np.mean(np.std(X, axis=0))) or 1.0
            var_y = float(np.var(yc)) or 1.0
            starts = []
            for ls0 in (0.3 * spread, spread, 3.0 * spread):
                for sn_frac in (0.01, 0.2):
                    starts.append(np.log([ls0, var_y,
                                          sn_frac * var_y]))
            best = None
            for s0 in starts:
                res = minimize(neg_log_marglik, s0, method="L-BFGS-B",
                               bounds=[(-12, 12)] * 3)
                if best is None or res.fun < best.fun:
                    best = res
            ls, sf2, sn2 = (float(v) for v in np.exp(best.x))

        K = kernel(X, X, ls, sf2) + (sn2 + 1e-10) * np.eye(n)
        L = np.linalg.cholesky(K)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, yc))
        log_marglik = -neg_log_marglik(np.log([ls, sf2, sn2]))
        Ks = kernel(X, Xtest, ls, sf2)          # n x n_test
        mu = y_mean + Ks.T @ alpha
        V = np.linalg.solve(L, Ks)              # L^-1 Ks
        var = sf2 - np.sum(V ** 2, axis=0)
        var = np.maximum(var, 0.0)
        sd = np.sqrt(var)

        row = {
            "lengthScale": num(ls),
            "signalVar": num(sf2),
            "noiseVar": num(sn2),
            "logMargLik": num(log_marglik),
            "yMean": num(y_mean),
            "predSdObs": np.sqrt(var + sn2).reshape(-1, 1),
        }
        info = StructArray(list(row), [[row]])
        return multi_out(it, [mu.reshape(-1, 1), sd.reshape(-1, 1),
                              info])

    help_text = (
        "[mu, sd, info] = gpReg(X, y, Xtest [, hyper])\n"
        "رگرسیون فرایند گاوسی با هستهٔ مربع-نمایی: طول‌مقیاس، "
        "واریانس سیگنال و واریانس نویز با بیشینه‌کردن لگاریتم "
        "درست‌نمایی حاشیه‌ای دقیق (شروع چندگانه) برآورد می‌شوند، "
        "مگر hyper = [lengthScale signalVar noiseVar] داده شود. mu "
        "و sd میانگین و انحراف پسین تابع نهفته در Xtest است "
        "(انحراف مشاهده با نویز در info.predSdObs) و "
        "info.logMargLik شواهد مدل است.\n"
        "مثال: X = (0:0.5:3)'; y = sin(X); [mu, sd, info] = "
        "gpReg(X, y, [0.25; 1.25; 2.75])")
    return {"gpReg": (gpreg, help_text, (-1, 3), "آمار و احتمال")}
