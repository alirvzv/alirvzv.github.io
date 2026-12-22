"""Phase 406: bayeslogreg - Bayesian logistic regression (Laplace).

Gaussian prior beta ~ N(0, tau2 I).  The posterior mode (MAP) is
found by Newton-Raphson on the log posterior (strictly concave, so
the mode is unique and finite even under complete separation,
unlike the plain MLE), the Laplace approximation gives
beta | y ~approx N(beta_MAP, H^-1) with H the negative Hessian at
the mode, and the Laplace log evidence follows.  info also carries
fitted probabilities and the posterior predictive probability at X
under the probit approximation to the logistic-normal integral.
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
                f"bayeslogreg: {what} ماتریس عددی است") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0 \
                or np.iscomplexobj(a):
            raise EvalError(
                f"bayeslogreg: {what} ماتریس عددی حقیقی ناتهی است")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"bayeslogreg: {what} باید متناهی باشد")
        return a

    def scal(v, what):
        a = mat(v, what)
        if a.size != 1:
            raise EvalError(f"bayeslogreg: {what} اسکالر است")
        return float(a.ravel()[0])

    def bayeslogreg(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "bayeslogreg دو یا سه ورودی می‌خواهد: "
                "[betaMAP, betaCov, logEvidence, info] = "
                "bayeslogreg(X, y [, tau2])")
        X = mat(a[0], "X")
        yv = mat(a[1], "y")
        if min(yv.shape) != 1:
            raise EvalError("bayeslogreg: y بردار پاسخ صفر و یک است")
        y = yv.ravel()
        n, p = X.shape
        if len(y) != n:
            raise EvalError(
                "bayeslogreg: شمار سطرهای X و طول y برابر نیست")
        if not np.all((y == 0) | (y == 1)):
            raise EvalError("bayeslogreg: y فقط صفر و یک می‌گیرد")
        if y.sum() == 0 or y.sum() == n:
            raise EvalError(
                "bayeslogreg: هر دو کلاس باید در y حاضر باشند")
        tau2 = scal(a[2], "tau2") if len(a) >= 3 else 10.0
        if tau2 <= 0:
            raise EvalError(
                "bayeslogreg: tau2 واریانس پیشین beta و مثبت است")

        def sigmoid(z):
            return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)),
                            np.exp(z) / (1.0 + np.exp(z)))

        def log_post(beta):
            z = X @ beta
            # log sigmoid stable form: y*z - log(1 + exp(z)).
            ll = float(np.sum(y * z - np.logaddexp(0.0, z)))
            return ll - 0.5 * float(beta @ beta) / tau2 \
                - 0.5 * p * math.log(2 * math.pi * tau2)

        beta = np.zeros(p)
        converged = False
        for _ in range(100):
            prob = sigmoid(X @ beta)
            w = prob * (1.0 - prob)
            grad = X.T @ (y - prob) - beta / tau2
            hess_neg = (X.T * w) @ X + np.eye(p) / tau2
            step = np.linalg.solve(hess_neg, grad)
            # Backtracking keeps Newton monotone on the concave
            # log posterior even from a far start.
            t = 1.0
            cur = log_post(beta)
            while t > 1e-10 and log_post(beta + t * step) < cur:
                t *= 0.5
            beta = beta + t * step
            if np.max(np.abs(t * step)) < 1e-12:
                converged = True
                break
        if not converged:
            raise EvalError(
                "bayeslogreg: نیوتن در 100 گام همگرا نشد")
        prob = sigmoid(X @ beta)
        w = prob * (1.0 - prob)
        hess_neg = (X.T * w) @ X + np.eye(p) / tau2
        cov = np.linalg.inv(hess_neg)
        cov = 0.5 * (cov + cov.T)
        sign, logdet_cov = np.linalg.slogdet(cov)
        if sign <= 0:
            raise EvalError("bayeslogreg: کوواریانس لاپلاس معین "
                            "مثبت نیست")
        # Laplace evidence: log p(y) ~= log p(y, beta_MAP)
        # + (p/2) log(2pi) + (1/2) log|H^-1|.
        log_ev = log_post(beta) + 0.5 * p * math.log(2 * math.pi) \
            + 0.5 * logdet_cov
        # Posterior predictive prob. via probit approximation:
        # E[sigmoid(z)] ~= sigmoid(mu / sqrt(1 + pi var/8)).
        mu = X @ beta
        var = np.einsum("ij,jk,ik->i", X, cov, X)
        pred_prob = sigmoid(mu / np.sqrt(1.0 + math.pi * var / 8.0))
        # In-sample log loss of the predictive probabilities.
        eps = 1e-15
        log_loss = -float(np.mean(
            y * np.log(np.maximum(pred_prob, eps))
            + (1 - y) * np.log(np.maximum(1 - pred_prob, eps))))

        row = {
            "betaMAP": beta.reshape(-1, 1),
            "betaSd": np.sqrt(np.diag(cov)).reshape(-1, 1),
            "logEvidence": num(log_ev),
            "fittedProb": prob.reshape(-1, 1),
            "predProb": pred_prob.reshape(-1, 1),
            "logLoss": num(log_loss),
            "tau2": num(tau2),
        }
        info = StructArray(list(row), [[row]])
        return multi_out(it, [beta.reshape(-1, 1), cov,
                              num(log_ev), info])

    help_text = (
        "[betaMAP, betaCov, logEvidence, info] = bayeslogreg(X, y "
        "[, tau2])\n"
        "رگرسیون لجستیک بیزی با پیشین beta ~ N(0, tau2*I) و تقریب "
        "لاپلاس: مد پسین با نیوتن روی لگاریتم پسین (اکیداً مقعر، پس "
        "حتی در جدایی کامل متناهی و یکتاست)، کوواریانس وارون هسین "
        "در مد و شواهد مدل از تقریب لاپلاس. info احتمال برازش و "
        "احتمال پیش‌بینی پسین (تقریب پروبیت انتگرال لجستیک-نرمال) "
        "و زیان لگاریتمی را دارد. y صفر و یک است.\n"
        "مثال: X = [ones(6,1) [-2;-1;0;0;1;2]]; y = [0;0;0;1;1;1]; "
        "[b, C, logEv, info] = bayeslogreg(X, y)")
    return {"bayeslogreg": (bayeslogreg, help_text, (-1, 4),
                            "آمار و احتمال")}
