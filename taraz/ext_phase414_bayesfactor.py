"""Phase 414: bayesfactor - Bayes factor between regression models.

Compares two linear models on the same response by their exact
log marginal likelihoods under the normal-inverse-gamma prior of
phase 405 (beta | sigma2 ~ N(0, tau2 sigma2 I), sigma2 ~
InvGamma(a0, b0)): logBF12 = log p(y | M1) - log p(y | M2).  The
models are given as two design matrices, so nested and non-nested
comparisons both work.  info adds the posterior model probability
under equal prior odds and Jeffreys' verbal scale.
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
                f"bayesfactor: {what} ماتریس عددی است") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0 \
                or np.iscomplexobj(a):
            raise EvalError(
                f"bayesfactor: {what} ماتریس عددی حقیقی ناتهی است")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"bayesfactor: {what} باید متناهی باشد")
        return a

    def scal(v, what):
        a = mat(v, what)
        if a.size != 1:
            raise EvalError(f"bayesfactor: {what} اسکالر است")
        return float(a.ravel()[0])

    def bayesfactor(it, a):
        if not 3 <= len(a) <= 6:
            raise EvalError(
                "bayesfactor سه تا شش ورودی می‌خواهد: [logBF, info] "
                "= bayesfactor(X1, X2, y [, tau2, a0, b0])")
        X1 = mat(a[0], "X1")
        X2 = mat(a[1], "X2")
        yv = mat(a[2], "y")
        if min(yv.shape) != 1:
            raise EvalError("bayesfactor: y بردار پاسخ است")
        y = yv.ravel()
        n = len(y)
        if X1.shape[0] != n or X2.shape[0] != n:
            raise EvalError(
                "bayesfactor: شمار سطرهای X1 و X2 و طول y برابر "
                "نیست")
        tau2 = scal(a[3], "tau2") if len(a) >= 4 else 100.0
        a0 = scal(a[4], "a0") if len(a) >= 5 else 0.01
        b0 = scal(a[5], "b0") if len(a) >= 6 else 0.01
        if tau2 <= 0 or a0 <= 0 or b0 <= 0:
            raise EvalError("bayesfactor: tau2 و a0 و b0 مثبت‌اند")

        def log_evidence(X):
            p = X.shape[1]
            Vn_inv = X.T @ X + np.eye(p) / tau2
            Vn = np.linalg.inv(Vn_inv)
            mn = Vn @ (X.T @ y)
            an = a0 + 0.5 * n
            bn = b0 + 0.5 * float(y @ y - mn @ Vn_inv @ mn)
            if bn <= 0:
                raise EvalError(
                    "bayesfactor: مقیاس پسین sigma2 نامثبت شد")
            sign, logdet_vn = np.linalg.slogdet(Vn)
            if sign <= 0:
                raise EvalError(
                    "bayesfactor: ماتریس پسین معین مثبت نیست")
            return (-0.5 * n * math.log(2 * math.pi)
                    - 0.5 * p * math.log(tau2)
                    + 0.5 * logdet_vn
                    + a0 * math.log(b0) - an * math.log(bn)
                    + math.lgamma(an) - math.lgamma(a0))

        log_ev1 = log_evidence(X1)
        log_ev2 = log_evidence(X2)
        log_bf = log_ev1 - log_ev2
        # Posterior probability of M1 under equal prior odds.
        if log_bf >= 0:
            post1 = 1.0 / (1.0 + math.exp(-log_bf))
        else:
            e = math.exp(log_bf)
            post1 = e / (1.0 + e)
        strength = abs(log_bf)
        if strength < 0.5:
            verdict = "شاهدی در کار نیست"
        elif strength < 1.0:
            verdict = "شاهد ضعیف"
        elif strength < 2.0:
            verdict = "شاهد مثبت"
        elif strength < 5.0:
            verdict = "شاهد قوی"
        else:
            verdict = "شاهد بسیار قوی"
        favoured = "مدل یکم" if log_bf > 0 else \
            ("مدل دوم" if log_bf < 0 else "هیچ‌کدام")
        row = {
            "logBF12": num(log_bf),
            "BF12": num(math.exp(log_bf)) if log_bf < 700
            else num(np.inf),
            "logEvidence1": num(log_ev1),
            "logEvidence2": num(log_ev2),
            "postProb1": num(post1),
            "postProb2": num(1.0 - post1),
            "favoured": favoured,
            "verdict": verdict,
            "tau2": num(tau2),
        }
        info = StructArray(list(row), [[row]])
        return multi_out(it, [num(log_bf), info])

    help_text = (
        "[logBF, info] = bayesfactor(X1, X2, y [, tau2, a0, b0])\n"
        "عامل بیز میان دو مدل رگرسیون خطی روی یک پاسخ: تفاضل "
        "لگاریتم شواهد دقیق هر مدل زیر پیشین نرمال-وارون‌گاما "
        "(beta|sigma2 ~ N(0, tau2*sigma2*I)). logBF مثبت به سود "
        "مدل یکم است؛ مدل‌ها می‌توانند تودرتو یا ناتودرتو باشند و "
        "جریمهٔ پیچیدگی خودکار در شواهد هست. info احتمال پسین هر "
        "مدل با شانس پیشین برابر و درجهٔ شاهد جفریز را دارد. "
        "حساسیت به tau2 را با تغییر آن بسنجید.\n"
        "مثال: x = (1:8)'; y = 1 + 2*x + 0.1*sin(x); [logBF, "
        "info] = bayesfactor([ones(8,1) x], ones(8,1), y)")
    return {"bayesfactor": (bayesfactor, help_text, (-1, 2),
                            "آمار و احتمال")}
