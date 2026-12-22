"""Phase 419: vecm - vector error-correction model estimation.

dY_t = alpha*(beta'*Y_{t-1}) + sum_{i=1}^{p-1} Gamma_i dY_{t-i}
       + c + e_t,  e_t ~ N(0, Sigma).
beta is the Johansen maximum-likelihood estimate at the given
rank (eigenvectors of the reduced-rank regression, normalised so
the first row of beta is 1 for rank 1 and the top rank-by-rank
block is the identity in general); alpha, Gamma and c then follow
by OLS conditional on beta.  Rank 0 is a VAR in differences and
rank k a VAR in levels (beta = I).  Forecasts iterate the model
in levels; forecast standard errors propagate the innovation
covariance through the companion form (parameter uncertainty
ignored, as usual).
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

    def vecm(it, a):
        if len(a) < 2:
            err("vecm دو ورودی می‌خواهد: model = vecm(Y, rank)")
        Y = matrix("vecm", a[0])
        T, k = Y.shape
        if k < 2:
            err("vecm: دست‌کم دو سری لازم است (ستون‌های Y)")
        if T < 30:
            err("vecm: دست‌کم 30 مشاهده لازم است")
        if np.any(Y.std(axis=0) == 0):
            err("vecm: ستون ثابت در Y هست")
        try:
            rf = float(scalar(a[1]))
        except EvalError:
            err("vecm: rank عدد صحیح میان 0 و شمار سری‌هاست")
        if rf != int(rf) or rf < 0 or rf > k:
            err("vecm: rank عدد صحیح میان 0 و شمار سری‌هاست")
        rank = int(rf)
        opts = name_value("vecm", list(a[2:]), ["Lags", "Horizon"])
        lags = 1
        if "Lags" in opts:
            try:
                lf = float(scalar(opts["Lags"]))
            except EvalError:
                err("vecm: Lags مرتبهٔ VAR، عدد صحیح مثبت است")
            if lf != int(lf) or lf < 1 or lf > T // 10:
                err("vecm: Lags مرتبهٔ VAR، عدد صحیح مثبت و کوچک "
                    "نسبت به T است")
            lags = int(lf)
        horizon = 10
        if "Horizon" in opts:
            try:
                hf = float(scalar(opts["Horizon"]))
            except EvalError:
                err("vecm: Horizon عدد صحیح مثبت است")
            if hf != int(hf) or hf < 1:
                err("vecm: Horizon عدد صحیح مثبت است")
            horizon = int(hf)
        dY = np.diff(Y, axis=0)
        dep = dY[lags - 1:]
        level = Y[lags - 1:T - 1]
        nobs = len(dep)
        zcols = [np.ones((nobs, 1))]
        for i in range(1, lags):
            zcols.append(dY[lags - 1 - i:T - 1 - i])
        Z = np.column_stack(zcols)

        def resid_of(M):
            coef, *_ = np.linalg.lstsq(Z, M, rcond=None)
            return M - Z @ coef

        if rank == 0:
            beta = np.zeros((k, 0))
        elif rank == k:
            beta = np.eye(k)
        else:
            R0 = resid_of(dep)
            R1 = resid_of(level)
            S00 = R0.T @ R0 / nobs
            S11 = R1.T @ R1 / nobs
            S01 = R0.T @ R1 / nobs
            try:
                M = np.linalg.solve(
                    S11, S01.T @ np.linalg.solve(S00, S01))
            except np.linalg.LinAlgError:
                err("vecm: ماتریس‌های گشتاور تکین‌اند")
            evals, evecs = np.linalg.eig(M)
            order = np.argsort(-evals.real)
            beta = evecs.real[:, order][:, :rank]
            top = beta[:rank, :]
            if abs(np.linalg.det(top)) < 1e-12:
                # Fall back to column-wise first-element scaling.
                for j in range(rank):
                    if abs(beta[0, j]) > 1e-10:
                        beta[:, j] /= beta[0, j]
            else:
                beta = beta @ np.linalg.inv(top)
        # OLS conditional on beta: dep ~ [level@beta, Z].
        blocks = []
        if rank > 0:
            blocks.append(level @ beta)
        blocks.append(Z)
        X = np.column_stack(blocks)
        coef, *_ = np.linalg.lstsq(X, dep, rcond=None)
        resid = dep - X @ coef
        Sigma = resid.T @ resid / nobs
        sign, logdet = np.linalg.slogdet(Sigma)
        if sign <= 0:
            err("vecm: کوواریانس پسماندها تکین است")
        ll = -0.5 * nobs * (k * math.log(2 * math.pi) + logdet + k)
        if rank > 0:
            alpha_m = coef[:rank, :].T.copy()     # k x rank
            rest = coef[rank:, :]
        else:
            alpha_m = np.zeros((k, 0))
            rest = coef
        const = rest[0, :].copy()
        Gamma = np.zeros((k, k, max(lags - 1, 0)))
        for i in range(lags - 1):
            Gamma[:, :, i] = rest[1 + i * k:1 + (i + 1) * k, :].T
        Pi = alpha_m @ beta.T if rank > 0 else np.zeros((k, k))
        # Levels VAR coefficients A1..Ap for forecasting.
        A = [np.eye(k) + Pi + (Gamma[:, :, 0] if lags > 1 else 0)]
        for i in range(2, lags):
            A.append(Gamma[:, :, i - 1] - Gamma[:, :, i - 2])
        if lags > 1:
            A.append(-Gamma[:, :, lags - 2])
        # Forecast: iterate levels; covariance via companion form.
        hist = [Y[T - 1 - i].copy() for i in range(lags)]
        fc = np.empty((horizon, k))
        dim = k * lags
        comp = np.zeros((dim, dim))
        for i, Ai in enumerate(A):
            comp[:k, i * k:(i + 1) * k] = Ai
        if lags > 1:
            comp[k:, :-k] = np.eye(k * (lags - 1))
        J = np.zeros((k, dim))
        J[:, :k] = np.eye(k)
        cov_state = np.zeros((dim, dim))
        innov = np.zeros((dim, dim))
        innov[:k, :k] = Sigma
        fc_se = np.empty((horizon, k))
        for h in range(horizon):
            nxt = const.copy()
            for i, Ai in enumerate(A):
                nxt = nxt + Ai @ hist[i]
            fc[h] = nxt
            hist = [nxt] + hist[:-1]
            cov_state = comp @ cov_state @ comp.T + innov
            fc_se[h] = np.sqrt(np.maximum(
                np.diag(J @ cov_state @ J.T), 0.0))
        npar = k * rank + rank * (k - rank) + k * k * (lags - 1) \
            + k + k * (k + 1) // 2
        model = StructArray(
            ["Alpha", "Beta", "Gamma", "Constant", "Pi", "Residuals",
             "Sigma", "LogLikelihood", "Rank", "Lags", "Forecast",
             "ForecastSE", "AIC", "BIC", "NObs"],
            [[{"Alpha": alpha_m, "Beta": beta, "Gamma": Gamma,
               "Constant": const.reshape(-1, 1), "Pi": Pi,
               "Residuals": resid, "Sigma": Sigma,
               "LogLikelihood": num(ll), "Rank": num(rank),
               "Lags": num(lags), "Forecast": fc,
               "ForecastSE": fc_se,
               "AIC": num(-2 * ll + 2 * npar),
               "BIC": num(-2 * ll + npar * math.log(nobs)),
               "NObs": num(nobs)}]])
        return multi_out(it, [model])

    return {"vecm": (
        vecm,
        "model = vecm(Y, rank, 'Lags', 2, 'Horizon', 12)\n"
        "برآورد مدل تصحیح خطای برداری برای ماتریس T در k سری با "
        "رتبهٔ هم‌انباشتگی rank (از johansen): beta برآورد "
        "درست‌نمایی بیشینهٔ یوهانسن (بلوک بالای آن همانی) و "
        "alpha و Gamma و ثابت با OLS مشروط بر beta. ساختار model "
        "شامل Alpha و Beta و Gamma (k در k در Lags-1) و Pi و "
        "پسماندها و Sigma و LogLikelihood و پیش‌بینی Horizon "
        "گامی در سطح با خطای معیار ForecastSE است. rank=0 یعنی "
        "VAR در تفاضل و rank=k یعنی VAR در سطح.\n"
        "مثال: t = (1:200)'; x = cumsum(sin(t)); "
        "model = vecm([x x + sin(3*t)], 1, 'Horizon', 6)",
        (-1, 1), "مالی و اقتصادسنجی")}
