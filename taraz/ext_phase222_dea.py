"""Phase 222: DEA envelopment models. deaccr is the CCR model
(constant returns to scale), deabcc the BCC model (variable returns,
sum of lambda = 1). Both are input-oriented: contract inputs
radially at fixed output, then a second phase maximises normalised
slacks at the radial optimum so weakly efficient units are exposed.
(The core already ships a general dea(); these are the two named
models with the same conventions, implemented independently.)"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def mat(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name} باید ماتریس عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"{name} باید ماتریس عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"{name} ماتریس دوبعدی ناتهی می‌خواهد")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{name} مقدار نامتناهی یا NaN دارد")
        return a

    def make(fname, bcc):
        def fn(it, a):
            if len(a) != 2:
                raise EvalError(
                    f"{fname} دو ورودی می‌خواهد: "
                    f"[eff, lambda, slackIn, slackOut, info] = "
                    f"{fname}(X, Y)")
            from scipy.optimize import linprog
            X = mat(f"{fname}: X", a[0])
            Y = mat(f"{fname}: Y", a[1])
            if X.shape[0] != Y.shape[0]:
                raise EvalError(
                    f"{fname}: X و Y شمار سطر یکسان می‌خواهند، "
                    "یک سطر برای هر واحد DMU")
            if np.any(X < 0) or np.any(Y < 0):
                raise EvalError(
                    f"{fname}: ورودی و خروجی منفی نمی‌شوند")
            if np.any(X.sum(axis=1) <= 0) or \
                    np.any(Y.sum(axis=1) <= 0):
                raise EvalError(
                    f"{fname}: هر DMU دست‌کم یک ورودی و یک خروجی "
                    "مثبت می‌خواهد")
            n, m = X.shape
            s = Y.shape[1]
            eff = np.zeros(n)
            lam = np.zeros((n, n))
            slack_in = np.zeros((n, m))
            slack_out = np.zeros((n, s))
            for i in range(n):
                # Phase 1: min theta s.t. X'lam <= theta*x_i,
                # Y'lam >= y_i, lam >= 0 (+ sum lam = 1 for BCC).
                c = np.concatenate([[1.0], np.zeros(n)])
                A_ub = np.vstack([
                    np.hstack([-X[i].reshape(m, 1), X.T]),
                    np.hstack([np.zeros((s, 1)), -Y.T])])
                b_ub = np.concatenate([np.zeros(m), -Y[i]])
                A_eq = b_eq = None
                if bcc:
                    A_eq = np.hstack([[0.0], np.ones(n)]).reshape(1, -1)
                    b_eq = np.array([1.0])
                r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq,
                            b_eq=b_eq,
                            bounds=[(0, None)] * (n + 1),
                            method="highs")
                if not r.success:
                    raise EvalError(
                        f"{fname}: حل LP واحد {i + 1} نشد")
                theta = min(max(r.x[0], 0.0), 1.0)
                eff[i] = theta
                # Phase 2: at theta fixed, maximise normalised
                # slacks: X'lam + s- = theta*x_i, Y'lam - s+ = y_i.
                w_in = np.where(X[i] > 0, 1.0 / np.maximum(X[i], 1e-12), 0)
                w_out = np.where(Y[i] > 0, 1.0 / np.maximum(Y[i], 1e-12), 0)
                c2 = np.concatenate([np.zeros(n), -w_in, -w_out])
                A_eq2 = np.block([
                    [X.T, np.eye(m), np.zeros((m, s))],
                    [Y.T, np.zeros((s, m)), -np.eye(s)]])
                b_eq2 = np.concatenate([theta * X[i], Y[i]])
                if bcc:
                    A_eq2 = np.vstack([A_eq2, np.concatenate(
                        [np.ones(n), np.zeros(m + s)])])
                    b_eq2 = np.concatenate([b_eq2, [1.0]])
                r2 = linprog(c2, A_eq=A_eq2, b_eq=b_eq2,
                             bounds=[(0, None)] * (n + m + s),
                             method="highs")
                if not r2.success:
                    raise EvalError(
                        f"{fname}: مرحلهٔ اسلک واحد {i + 1} نشد")
                lam[i] = np.maximum(r2.x[:n], 0)
                slack_in[i] = np.maximum(r2.x[n:n + m], 0)
                slack_out[i] = np.maximum(r2.x[n + m:], 0)
            weak = ((eff >= 1 - 1e-9)
                    & ((slack_in.sum(axis=1) + slack_out.sum(axis=1))
                       > 1e-7)).astype(float)
            info = H["StructArray"](
                ["weak", "targetIn", "targetOut", "nEfficient"],
                [[{"weak": weak.reshape(-1, 1),
                   "targetIn": eff.reshape(-1, 1) * X - slack_in,
                   "targetOut": Y + slack_out,
                   "nEfficient": np.array(
                       [[float(np.sum((eff >= 1 - 1e-9)
                                       & (weak == 0)))]])}]])
            return H["multi_out"](
                it, [eff.reshape(-1, 1), lam, slack_in, slack_out,
                     info])
        return fn

    def help_for(fname, model_fa, extra):
        return (
            f"[eff, lambda, slackIn, slackOut, info] = {fname}(X, Y)\n"
            f"تحلیل پوششی داده {model_fa} با جهت ورودی: X ماتریس "
            "ورودی و Y ماتریس خروجی است و هر سطر یک واحد "
            f"تصمیم‌گیرنده DMU. {extra} eff(i) انقباض شعاعی ورودی "
            "واحد i با خروجی ثابت است (1 یعنی روی مرز) و lambda(i,:) "
            "وزن همتایان آن واحد. مرحلهٔ دوم در بهینهٔ شعاعی "
            "اسلک‌های نرمال‌شده را بیشینه می‌کند، پس eff برابر 1 با "
            "اسلک مثبت فقط کارایی ضعیف است و info.weak نشانش "
            "می‌دهد؛ info.targetIn و info.targetOut تصویر مرزی هر "
            "واحد است. خروجی تکی همان eff است.\n"
            f"مثال: [eff, lambda] = {fname}([1; 2; 2], [1; 2; 1])")

    return {
        "deaccr": (make("deaccr", False),
                   help_for("deaccr", "CCR",
                            "مدل CCR بازده ثابت به مقیاس دارد و "
                            "مجموع lambda آزاد است."),
                   (2, 5), "جعبه‌ابزار مهندسی صنایع"),
        "deabcc": (make("deabcc", True),
                   help_for("deabcc", "BCC",
                            "مدل BCC بازده متغیر به مقیاس دارد و "
                            "قید مجموع lambda برابر 1 مرز را محدب "
                            "می‌کند، پس کارایی BCC هرگز از CCR "
                            "کمتر نیست."),
                   (2, 5), "جعبه‌ابزار مهندسی صنایع"),
    }
