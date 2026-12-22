"""Phase 316: DEA slack-based measure (Tone 2001).

deasbm is the non-oriented SBM model: it penalises input excess and
output shortfall directly,

    rho = [1 - (1/m) sum_i s_i^- / x_i0]
          / [1 + (1/s) sum_r s_r^+ / y_r0],

unlike the radial CCR/BCC models (phase 222), so a weakly efficient
unit (radial score 1 with a positive slack) scores rho < 1 here.
The fractional program is linearised with t = 1 / denominator
(Charnes-Cooper): variables (t, Lambda = t*lambda, S- = t*s-,
S+ = t*s+), minimise t - (1/m) sum S_i^-/x_i0 subject to
t + (1/s) sum S_r^+/y_r0 = 1, X'Lambda + S- = t*x0,
Y'Lambda - S+ = t*y0; the 'vrs' variant adds sum Lambda = t.
rho = 1 iff every slack is zero (Pareto-Koopmans efficiency).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def mat(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"deasbm: {name} باید ماتریس عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"deasbm: {name} باید ماتریس عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"deasbm: {name} ماتریس دوبعدی ناتهی می‌خواهد")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"deasbm: {name} مقدار نامتناهی یا NaN دارد")
        return a

    def deasbm(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "deasbm دو یا سه ورودی می‌خواهد: "
                "[rho, lambda, slackIn, slackOut, info] = "
                "deasbm(X, Y, 'crs')")
        vrs = False
        if len(a) == 3:
            t = H["text_of"](a[2])
            if t is None or t.strip().lower() not in ("crs", "vrs"):
                raise EvalError(
                    "deasbm: مدل باید 'crs' (بازده ثابت) یا 'vrs' "
                    "(بازده متغیر) باشد")
            vrs = t.strip().lower() == "vrs"
        from scipy.optimize import linprog
        X = mat("X", a[0])
        Y = mat("Y", a[1])
        if X.shape[0] != Y.shape[0]:
            raise EvalError(
                "deasbm: X و Y شمار سطر یکسان می‌خواهند، یک سطر "
                "برای هر واحد DMU")
        if np.any(X <= 0) or np.any(Y <= 0):
            raise EvalError(
                "deasbm: SBM ورودی و خروجی اکیداً مثبت می‌خواهد، "
                "چون اسلک‌ها بر مقدار خود واحد تقسیم می‌شوند")
        n, m = X.shape
        s = Y.shape[1]
        rho = np.zeros(n)
        lam = np.zeros((n, n))
        slack_in = np.zeros((n, m))
        slack_out = np.zeros((n, s))
        # Variable order: t, Lambda(n), S-(m), S+(s).
        for i in range(n):
            c = np.concatenate([[1.0], np.zeros(n),
                                -1.0 / (m * X[i]), np.zeros(s)])
            A_eq = np.block([
                [np.array([[1.0]]), np.zeros((1, n)),
                 np.zeros((1, m)), (1.0 / (s * Y[i])).reshape(1, -1)],
                [-X[i].reshape(m, 1), X.T, np.eye(m),
                 np.zeros((m, s))],
                [-Y[i].reshape(s, 1), Y.T, np.zeros((s, m)),
                 -np.eye(s)]])
            b_eq = np.concatenate([[1.0], np.zeros(m + s)])
            if vrs:
                A_eq = np.vstack([A_eq, np.concatenate(
                    [[-1.0], np.ones(n), np.zeros(m + s)])])
                b_eq = np.concatenate([b_eq, [0.0]])
            r = linprog(c, A_eq=A_eq, b_eq=b_eq,
                        bounds=[(0, None)] * (1 + n + m + s),
                        method="highs")
            if not r.success or r.x[0] <= 0:
                raise EvalError(f"deasbm: حل LP واحد {i + 1} نشد")
            t = r.x[0]
            rho[i] = min(max(r.fun, 0.0), 1.0)
            lam[i] = np.maximum(r.x[1:1 + n], 0) / t
            slack_in[i] = np.maximum(r.x[1 + n:1 + n + m], 0) / t
            slack_out[i] = np.maximum(r.x[1 + n + m:], 0) / t
        info = H["StructArray"](
            ["targetIn", "targetOut", "nEfficient", "model"],
            [[{"targetIn": X - slack_in,
               "targetOut": Y + slack_out,
               "nEfficient": np.array(
                   [[float(np.sum(rho >= 1 - 1e-9))]]),
               "model": "vrs" if vrs else "crs"}]])
        return H["multi_out"](
            it, [rho.reshape(-1, 1), lam, slack_in, slack_out, info])

    help_text = (
        "[rho, lambda, slackIn, slackOut, info] = deasbm(X, Y, model)\n"
        "تحلیل پوششی داده با سنجهٔ مبتنی بر اسلک SBM تون (2001)، "
        "بی‌جهت: X ورودی و Y خروجی است و هر سطر یک واحد DMU؛ model "
        "برابر 'crs' (پیش‌فرض، بازده ثابت) یا 'vrs' (بازده متغیر) "
        "است و همهٔ مقادیر باید اکیداً مثبت باشند. برخلاف مدل‌های "
        "شعاعی CCR و BCC، اینجا مازاد ورودی و کسری خروجی مستقیم "
        "جریمه می‌شوند: rho(i) کسر [1 منهای میانگین اسلک ورودی "
        "نسبی] بر [1 به‌علاوهٔ میانگین اسلک خروجی نسبی] است، پس "
        "واحدِ فقط ضعیفاً کارا (امتیاز شعاعی 1 با اسلک مثبت) اینجا "
        "rho کمتر از 1 می‌گیرد و rho برابر 1 یعنی کارایی کامل "
        "پارتو-کوپمنز با همهٔ اسلک‌های صفر. lambda(i,:) وزن "
        "همتایان، slackIn و slackOut اسلک‌ها و info.targetIn و "
        "info.targetOut تصویر مرزی هر واحد است. خروجی تکی همان rho "
        "است.\n"
        "مثال: [rho, lambda] = deasbm([1 1; 1 2; 2 2], [1; 1; 1])")
    return {"deasbm": (deasbm, help_text, (-1, 5),
                        "جعبه‌ابزار مهندسی صنایع")}
