"""Phase 288: mnrfit - multinomial (nominal) logistic regression.

Replacement topic: the requested name 'glmfit' already exists in
mr.BUILTINS.  This fits the K-category generalisation by full
Newton-Raphson on the multinomial log-likelihood with the last
category as baseline, step-halving to guarantee ascent, and standard
errors from the inverse observed information.  Deviance is against
the saturated model.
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

    def real_mat(name, v, what):
        if text_of(v) is not None:
            err(f"{name}: {what} عددی است، نه رشته")
        a = as_array(v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            err(f"{name}: {what} ماتریس دوبعدی ناتهی است")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err(f"{name}: {what} باید حقیقی باشد")
            a = a.real
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            err(f"{name}: {what} باید متناهی باشد (NaN و Inf نه)")
        return a

    def mnrfit(it, a):
        if len(a) < 2:
            err("mnrfit دو ورودی می‌خواهد: [B, dev, stats] = "
                "mnrfit(X, y)")
        X = real_mat("mnrfit", a[0], "X")
        yv = real_mat("mnrfit", a[1], "y")
        if min(yv.shape) != 1:
            err("mnrfit: y بردار برچسب رده‌هاست (1 تا K)")
        y = yv.ravel()
        n, p = X.shape
        if len(y) != n:
            err("mnrfit: شمار سطرهای X و طول y یکی است")
        if np.any(y != np.round(y)) or np.any(y < 1):
            err("mnrfit: برچسب‌های y عددهای صحیح 1 تا K اند")
        K = int(y.max())
        if K < 2:
            err("mnrfit: دست‌کم دو رده لازم است")
        counts = np.bincount(y.astype(int), minlength=K + 1)[1:]
        if np.any(counts == 0):
            err("mnrfit: هر ردهٔ 1 تا K دست‌کم یک مشاهده می‌خواهد")
        if n <= (p + 1) * (K - 1):
            err("mnrfit: مشاهده‌ها از پارامترها بیشتر باشند")
        opts = name_value("mnrfit", list(a[2:]), ["MaxIter", "Tol"])
        max_iter, tol = 100, 1e-10
        if "MaxIter" in opts:
            try:
                mv = float(scalar(opts["MaxIter"]))
            except EvalError:
                err("mnrfit: MaxIter عدد صحیح مثبت است")
            if mv != int(mv) or mv < 1:
                err("mnrfit: MaxIter عدد صحیح مثبت است")
            max_iter = int(mv)
        if "Tol" in opts:
            try:
                tol = float(scalar(opts["Tol"]))
            except EvalError:
                err("mnrfit: Tol عدد مثبت است")
            if not 0 < tol < 1:
                err("mnrfit: Tol میان 0 و 1 است")

        Xd = np.hstack([np.ones((n, 1)), X])
        q = p + 1
        m = K - 1
        Y = np.zeros((n, m))
        for c in range(m):
            Y[:, c] = (y == c + 1)

        def probs(B):
            eta = Xd @ B
            eta = np.hstack([eta, np.zeros((n, 1))])
            eta -= eta.max(axis=1, keepdims=True)
            e = np.exp(eta)
            return e / e.sum(axis=1, keepdims=True)

        def loglik(B):
            P = probs(B)
            return float(np.sum(np.log(np.maximum(
                P[np.arange(n), y.astype(int) - 1], 1e-300))))

        def grad_hess(B):
            P = probs(B)[:, :m]
            G = Xd.T @ (Y - P)
            # Observed information blocks: X' diag(Pc(d_cd - Pd)) X.
            Info = np.zeros((q * m, q * m))
            for c in range(m):
                for d in range(m):
                    w = P[:, c] * ((1.0 if c == d else 0.0) - P[:, d])
                    Info[c * q:(c + 1) * q, d * q:(d + 1) * q] = \
                        Xd.T @ (Xd * w[:, None])
            return G, Info

        B = np.zeros((q, m))
        ll = loglik(B)
        converged = False
        iters = 0
        for iters in range(1, max_iter + 1):
            G, Info = grad_hess(B)
            g = G.T.ravel()  # category-major, matches Info blocks
            if np.max(np.abs(g)) < tol * max(1.0, n):
                converged = True
                break
            try:
                step = np.linalg.solve(Info, g)
            except np.linalg.LinAlgError:
                err("mnrfit: ماتریس اطلاعات تکین است؛ ستون‌های X "
                    "هم‌خط‌اند یا جدایی کامل رخ داده است")
            step = step.reshape(m, q).T
            t = 1.0
            while t > 1e-12:
                Bn = B + t * step
                lln = loglik(Bn)
                if lln >= ll - 1e-12:
                    break
                t /= 2.0
            else:
                err("mnrfit: گام نیوتن پیشرفت نمی‌کند؛ داده‌ها "
                    "جدایی کامل دارند")
            B, ll = Bn, lln
            if np.max(np.abs(B)) > 50:
                err("mnrfit: ضرایب واگرا شدند؛ جدایی کامل رده‌ها "
                    "برآورد متناهی نمی‌دهد")
        if not converged:
            G, Info = grad_hess(B)
            if np.max(np.abs(G)) >= 1e-6 * max(1.0, n):
                err("mnrfit: در MaxIter همگرا نشد؛ MaxIter را "
                    "بیشتر کنید")
            converged = True
        _, Info = grad_hess(B)
        try:
            cov = np.linalg.inv(Info)
        except np.linalg.LinAlgError:
            err("mnrfit: ماتریس اطلاعات تکین است")
        se = np.sqrt(np.maximum(np.diag(cov), 0.0)).reshape(m, q).T
        z = B / se
        pval = np.array([[math.erfc(abs(v) / math.sqrt(2.0))
                          for v in row] for row in z])
        P = probs(B)
        dev = -2.0 * ll  # saturated log-likelihood is 0
        npar = q * m
        stats = StructArray(
            ["se", "z", "p", "loglik", "deviance", "aic", "bic",
             "fitted", "predicted", "counts", "iterations",
             "converged"],
            [[{
                "se": se, "z": z, "p": pval,
                "loglik": num(ll), "deviance": num(dev),
                "aic": num(-2 * ll + 2 * npar),
                "bic": num(-2 * ll + npar * math.log(n)),
                "fitted": P,
                "predicted":
                    (np.argmax(P, axis=1) + 1).astype(float)
                    .reshape(-1, 1),
                "counts": counts.astype(float).reshape(-1, 1),
                "iterations": num(iters),
                "converged": num(1.0 if converged else 0.0),
            }]])
        return multi_out(it, [B, num(dev), stats])

    return {"mnrfit": (
        mnrfit,
        "[B, dev, stats] = mnrfit(X, y)\n"
        "رگرسیون لجستیک چندجمله‌ای اسمی برای K رده (y از 1 تا K، "
        "ردهٔ آخر مبنا): B ماتریس (p+1) در (K-1) ضرایب با عرض از "
        "مبدأ در سطر نخست، dev انحراف نسبت به مدل اشباع، و برازش با "
        "نیوتن-رافسون کامل و نیم‌گام انجام می‌شود. stats دارای se و "
        "z و p و loglik و aic و bic و fitted (احتمال هر رده) و "
        "predicted است. ستون ثابت به X نیفزایید.\n"
        "مثال: [B, dev, stats] = mnrfit([-2; -1; 0; 1; 2; 3; -1.5; "
        "0.5; 1.5; 2.5; -0.5; 0.2; -2.5; 0.8; -0.2; 1.8], "
        "[1; 1; 2; 2; 2; 2; 1; 2; 1; 2; 1; 1; 1; 2; 2; 2])",
        (-1, 3), "آمار و احتمال")}
