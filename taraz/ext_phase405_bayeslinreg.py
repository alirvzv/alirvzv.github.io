"""Phase 405: bayeslinreg - exact Bayesian linear regression.

Normal-inverse-gamma conjugate prior
    beta | sigma2 ~ N(0, tau2 * sigma2 * I),  sigma2 ~ InvGamma(a0, b0)
gives a closed-form posterior and, crucially, a closed-form log
marginal likelihood (model evidence), so models can be compared
without sampling.  Defaults tau2=100, a0=b0=0.01 (weakly
informative).  The posterior of beta is a multivariate t; info
carries its scale matrix, degrees of freedom and the sigma2
posterior, plus the posterior predictive mean/variance at X.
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
            raise EvalError(
                f"bayeslinreg: {what} ماتریس عددی است") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0 \
                or np.iscomplexobj(a):
            raise EvalError(
                f"bayeslinreg: {what} ماتریس عددی حقیقی ناتهی است")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"bayeslinreg: {what} باید متناهی باشد")
        return a

    def scal(v, what):
        a = mat(v, what)
        if a.size != 1:
            raise EvalError(f"bayeslinreg: {what} اسکالر است")
        return float(a.ravel()[0])

    def bayeslinreg(it, a):
        if not 2 <= len(a) <= 5:
            raise EvalError(
                "bayeslinreg دو تا پنج ورودی می‌خواهد: "
                "[betaMean, betaCov, logEvidence, info] = "
                "bayeslinreg(X, y [, tau2, a0, b0])")
        X = mat(a[0], "X")
        yv = mat(a[1], "y")
        if min(yv.shape) != 1:
            raise EvalError("bayeslinreg: y بردار پاسخ است")
        y = yv.ravel()
        n, p = X.shape
        if len(y) != n:
            raise EvalError(
                "bayeslinreg: شمار سطرهای X و طول y برابر نیست")
        tau2 = scal(a[2], "tau2") if len(a) >= 3 else 100.0
        a0 = scal(a[3], "a0") if len(a) >= 4 else 0.01
        b0 = scal(a[4], "b0") if len(a) >= 5 else 0.01
        if tau2 <= 0 or a0 <= 0 or b0 <= 0:
            raise EvalError(
                "bayeslinreg: tau2 و a0 و b0 هر سه مثبت‌اند")

        # Posterior: V_n = (X'X + I/tau2)^-1, m_n = V_n X'y,
        # a_n = a0 + n/2, b_n = b0 + (y'y - m_n' V_n^-1 m_n)/2.
        Vn_inv = X.T @ X + np.eye(p) / tau2
        Vn = np.linalg.inv(Vn_inv)
        Vn = 0.5 * (Vn + Vn.T)
        mn = Vn @ (X.T @ y)
        an = a0 + 0.5 * n
        bn = b0 + 0.5 * float(y @ y - mn @ Vn_inv @ mn)
        if bn <= 0:
            raise EvalError("bayeslinreg: مقیاس پسین sigma2 نامثبت شد")
        # Log evidence: log p(y) from the NIG conjugacy,
        # -(n/2)log(2pi) - (p/2)log(tau2) + (1/2)log|Vn|
        # + a0 log b0 - an log bn + lgamma(an) - lgamma(a0).
        sign, logdet_vn = np.linalg.slogdet(Vn)
        if sign <= 0:
            raise EvalError("bayeslinreg: ماتریس پسین معین مثبت نیست")
        log_ev = (-0.5 * n * math.log(2 * math.pi)
                  - 0.5 * p * math.log(tau2)
                  + 0.5 * logdet_vn
                  + a0 * math.log(b0) - an * math.log(bn)
                  + math.lgamma(an) - math.lgamma(a0))
        # Marginal posterior of beta is t_{2 an}(mn, (bn/an) Vn);
        # its covariance is bn/(an-1) Vn when an > 1.
        beta_cov = (bn / (an - 1.0)) * Vn if an > 1 else \
            np.full((p, p), np.inf)
        sigma2_mean = bn / (an - 1.0) if an > 1 else np.inf
        # Posterior predictive at the training design:
        # mean X mn, var (bn/an) (1 + diag(X Vn X')).
        lev = np.einsum("ij,jk,ik->i", X, Vn, X)
        pred_mean = X @ mn
        pred_var = (bn / an) * (1.0 + lev)

        row = {
            "betaMean": mn.reshape(-1, 1),
            "betaSd": np.sqrt(np.diag(beta_cov)).reshape(-1, 1),
            "postScale": Vn,
            "df": num(2 * an),
            "aPost": num(an),
            "bPost": num(bn),
            "sigma2Mean": num(sigma2_mean),
            "sigmaMean": num(math.sqrt(sigma2_mean))
            if np.isfinite(sigma2_mean) else num(np.inf),
            "logEvidence": num(log_ev),
            "predMean": pred_mean.reshape(-1, 1),
            "predSd": np.sqrt(pred_var).reshape(-1, 1),
            "tau2": num(tau2),
        }
        info = StructArray(list(row), [[row]])
        return multi_out(it, [mn.reshape(-1, 1), beta_cov,
                              num(log_ev), info])

    help_text = (
        "[betaMean, betaCov, logEvidence, info] = bayeslinreg(X, y "
        "[, tau2, a0, b0])\n"
        "رگرسیون خطی بیزی دقیق با پیشین مزدوج نرمال-وارون‌گاما: "
        "beta|sigma2 ~ N(0, tau2*sigma2*I) و sigma2 ~ InvGamma(a0, "
        "b0). پسین beta توزیع t چندمتغیره است و لگاریتم شواهد مدل "
        "(حاشیه‌ای درست‌نمایی) بسته به دست می‌آید، پس مقایسهٔ مدل‌ها "
        "بدون نمونه‌برداری ممکن است. info مقیاس و درجهٔ آزادی پسین، "
        "میانگین sigma2 و میانگین و انحراف پیش‌بینی پسین در X را "
        "دارد.\n"
        "مثال: X = [ones(5,1) (1:5)']; y = [1.1; 2.9; 5.2; 6.8; "
        "9.1]; [b, C, logEv, info] = bayeslinreg(X, y)")
    return {"bayeslinreg": (bayeslinreg, help_text, (-1, 4),
                            "آمار و احتمال")}
