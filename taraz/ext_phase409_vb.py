"""Phase 409: vb - mean-field variational inference (CAVI).

Bayesian linear regression with prior beta ~ N(0, tau2 I) and
precision lambda = 1/sigma2 ~ Gamma(a0, b0) (rate form).  The
mean-field approximation q(beta) q(lambda) is fitted by coordinate
ascent (CAVI): each factor is updated in closed form given the
other, and the evidence lower bound (ELBO) is computed exactly at
every sweep, so convergence is certified by a monotone ELBO trace
rather than by parameter movement alone.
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
            raise EvalError(f"vb: {what} ماتریس عددی است") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0 \
                or np.iscomplexobj(a):
            raise EvalError(f"vb: {what} ماتریس عددی حقیقی ناتهی است")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"vb: {what} باید متناهی باشد")
        return a

    def scal(v, what):
        a = mat(v, what)
        if a.size != 1:
            raise EvalError(f"vb: {what} اسکالر است")
        return float(a.ravel()[0])

    def vb(it, a):
        if not 2 <= len(a) <= 5:
            raise EvalError(
                "vb دو تا پنج ورودی می‌خواهد: [betaMean, betaCov, "
                "elbo, info] = vb(X, y [, tau2, maxIter, tol])")
        X = mat(a[0], "X")
        yv = mat(a[1], "y")
        if min(yv.shape) != 1:
            raise EvalError("vb: y بردار پاسخ است")
        y = yv.ravel()
        n, p = X.shape
        if len(y) != n:
            raise EvalError("vb: شمار سطرهای X و طول y برابر نیست")
        if n <= p:
            raise EvalError("vb: مشاهده‌ها از پارامترها بیشتر باشند")
        tau2 = scal(a[2], "tau2") if len(a) >= 3 else 100.0
        if tau2 <= 0:
            raise EvalError("vb: tau2 واریانس پیشین beta و مثبت است")
        max_iter_f = scal(a[3], "maxIter") if len(a) >= 4 else 500.0
        if max_iter_f != int(max_iter_f) \
                or not 1 <= max_iter_f <= 100000:
            raise EvalError("vb: maxIter عدد صحیح میان 1 و 100000 است")
        max_iter = int(max_iter_f)
        tol = scal(a[4], "tol") if len(a) >= 5 else 1e-10
        if tol <= 0:
            raise EvalError("vb: tol تلرانس همگرایی ELBO و مثبت است")
        a0 = b0 = 0.01  # weak Gamma prior on the precision

        XtX = X.T @ X
        Xty = X.T @ y
        # Initialise q(lambda) from the OLS residual variance.
        beta_ols = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta_ols
        lam = n / max(float(resid @ resid), 1e-12)
        a_q = a0 + 0.5 * n
        b_q = a_q / lam
        m_q = beta_ols.copy()
        S_q = np.eye(p)
        elbo_trace = []

        def elbo(m_q, S_q, a_q, b_q):
            # E_q[log p(y,beta,lambda)] - E_q[log q], all closed
            # form.  E[lambda] = a_q/b_q, E[log lambda] =
            # digamma(a_q) - log b_q.
            from scipy.special import digamma, gammaln
            e_lam = a_q / b_q
            e_log_lam = digamma(a_q) - math.log(b_q)
            rss_e = float(np.sum((y - X @ m_q) ** 2)
                          + np.trace(XtX @ S_q))
            e_log_lik = 0.5 * n * (e_log_lam - math.log(2 * math.pi)) \
                - 0.5 * e_lam * rss_e
            e_log_prior_beta = -0.5 * p * math.log(2 * math.pi * tau2) \
                - 0.5 * (float(m_q @ m_q) + np.trace(S_q)) / tau2
            e_log_prior_lam = a0 * math.log(b0) - gammaln(a0) \
                + (a0 - 1) * e_log_lam - b0 * e_lam
            sign, logdet_s = np.linalg.slogdet(S_q)
            e_log_q_beta = -0.5 * (p * math.log(2 * math.pi)
                                   + logdet_s + p)
            e_log_q_lam = a_q * math.log(b_q) - gammaln(a_q) \
                + (a_q - 1) * e_log_lam - a_q
            return float(e_log_lik + e_log_prior_beta
                         + e_log_prior_lam
                         - e_log_q_beta - e_log_q_lam)

        converged = False
        for sweep in range(max_iter):
            e_lam = a_q / b_q
            # q(beta) = N(m, S), S = (E[lambda] XtX + I/tau2)^-1.
            S_q = np.linalg.inv(e_lam * XtX + np.eye(p) / tau2)
            S_q = 0.5 * (S_q + S_q.T)
            m_q = e_lam * (S_q @ Xty)
            # q(lambda) = Gamma(a0 + n/2, b0 + E[RSS]/2).
            rss_e = float(np.sum((y - X @ m_q) ** 2)
                          + np.trace(XtX @ S_q))
            a_q = a0 + 0.5 * n
            b_q = b0 + 0.5 * rss_e
            cur = elbo(m_q, S_q, a_q, b_q)
            elbo_trace.append(cur)
            if sweep > 0 and abs(cur - elbo_trace[-2]) \
                    < tol * (1.0 + abs(cur)):
                converged = True
                break

        row = {
            "betaMean": m_q.reshape(-1, 1),
            "betaSd": np.sqrt(np.diag(S_q)).reshape(-1, 1),
            "sigmaMean": num(math.sqrt(b_q / max(a_q - 1.0, 1e-12))),
            "lambdaShape": num(a_q),
            "lambdaRate": num(b_q),
            "elboFinal": num(elbo_trace[-1]),
            "iterations": num(len(elbo_trace)),
            "converged": H["logical_scalar"](converged),
            "tau2": num(tau2),
        }
        info = StructArray(list(row), [[row]])
        return multi_out(it, [m_q.reshape(-1, 1), S_q,
                              np.array(elbo_trace).reshape(-1, 1),
                              info])

    help_text = (
        "[betaMean, betaCov, elbo, info] = vb(X, y [, tau2, "
        "maxIter, tol])\n"
        "استنتاج وردشی میانگین‌میدان (CAVI) برای رگرسیون خطی بیزی: "
        "تقریب q(beta)q(lambda) با پیشین beta ~ N(0, tau2*I) و "
        "دقت lambda ~ Gamma(0.01, 0.01)؛ هر عامل به‌صورت بسته و "
        "نوبتی به‌روز می‌شود و کران پایین شواهد (ELBO) در هر گام "
        "دقیق حساب می‌شود، پس همگرایی با رد یکنوای ELBO گواهی "
        "می‌شود. elbo بردار رد ELBO و info میانگین sigma و شمار "
        "تکرارهاست.\n"
        "مثال: X = [ones(5,1) (1:5)']; y = [1.1; 2.9; 5.2; 6.8; "
        "9.1]; [b, C, elbo, info] = vb(X, y)")
    return {"vb": (vb, help_text, (-1, 4), "آمار و احتمال")}
