"""Phase 795: synthetic control method.

[w, stats] = synthcontrol(Y, t0)
    Y is T x (J+1): column 1 is the treated unit, the rest are
    donors; t0 is the first treated period (1-based).  w (J x 1,
    nonnegative, summing to 1) minimises the pre-treatment squared
    gap.  stats: gap path, fitted synthetic path, mean post effect,
    pre/post RMSPE and their ratio, and a placebo permutation p
    (each donor re-run as pseudo-treated; skipped, NaN, if J > 30).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def mat(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی ناتهی باشد")
        if np.iscomplexobj(a):
            raise EvalError(f"{name}: داده باید حقیقی باشد")
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: دادهٔ گمشده یا نامتناهی پذیرفته نیست")
        return a

    def simplex_weights(A, target):
        """min ||A w - target||^2 s.t. w >= 0, sum w = 1 (SLSQP)."""
        from scipy.optimize import minimize
        J = A.shape[1]
        if J == 1:
            return np.ones(1)
        Q = A.T @ A
        c = A.T @ target

        def obj(w):
            return float(w @ Q @ w - 2 * c @ w), 2 * (Q @ w - c)

        sol = minimize(obj, np.full(J, 1.0 / J), jac=True,
                       method="SLSQP",
                       bounds=[(0.0, 1.0)] * J,
                       constraints=[{"type": "eq",
                                     "fun": lambda w: np.sum(w) - 1,
                                     "jac": lambda w: np.ones(J)}],
                       options={"maxiter": 500, "ftol": 1e-14})
        w = np.clip(sol.x, 0, None)
        total = w.sum()
        if total <= 0:
            raise EvalError("synthcontrol: بهینه‌سازی وزن‌ها ناکام ماند")
        return w / total

    def synthcontrol(it, a):
        if len(a) != 2:
            raise EvalError("synthcontrol دو ورودی می‌خواهد: "
                            "[w, stats] = synthcontrol(Y, t0)")
        Y = mat("synthcontrol", a[0])
        T, Jp1 = Y.shape
        J = Jp1 - 1
        if J < 1:
            raise EvalError("synthcontrol: دست‌کم یک واحد اهداکننده "
                            "در ستون‌های پس از ستون نخست لازم است")
        t0 = float(H["scalar"](a[1]))
        if t0 != int(t0) or not 3 <= t0 <= T:
            raise EvalError("synthcontrol: t0 نخستین دورهٔ درمان "
                            "(یک‌مبنا) و میان ۳ و T است؛ دست‌کم دو "
                            "دورهٔ پیش از درمان و یک دورهٔ پس از آن "
                            "لازم است")
        t0 = int(t0)
        pre = slice(0, t0 - 1)
        post = slice(t0 - 1, T)
        treated = Y[:, 0]
        donors = Y[:, 1:]
        w = simplex_weights(donors[pre], treated[pre])
        fitted = donors @ w
        gap = treated - fitted
        rmspe_pre = float(np.sqrt(np.mean(gap[pre] ** 2)))
        rmspe_post = float(np.sqrt(np.mean(gap[post] ** 2)))
        ratio = rmspe_post / rmspe_pre if rmspe_pre > 0 else np.inf
        effect = float(np.mean(gap[post]))
        if J <= 30 and J >= 2:
            ratios = []
            for j in range(J):
                others = [c for c in range(J) if c != j]
                wj = simplex_weights(donors[pre][:, others],
                                     donors[pre, j])
                gapj = donors[:, j] - donors[:, others] @ wj
                rp = float(np.sqrt(np.mean(gapj[pre] ** 2)))
                rq = float(np.sqrt(np.mean(gapj[post] ** 2)))
                ratios.append(rq / rp if rp > 0 else np.inf)
            placebo_p = (1 + float(np.sum(
                np.array(ratios) >= ratio))) / (J + 1)
        else:
            placebo_p = float("nan")
        stats = StructArray(
            ["gap", "fitted", "effect", "rmspepre", "rmspepost",
             "ratio", "placebop", "npre", "npost"],
            [[{"gap": gap.reshape(-1, 1),
               "fitted": fitted.reshape(-1, 1),
               "effect": np.array([[effect]]),
               "rmspepre": np.array([[rmspe_pre]]),
               "rmspepost": np.array([[rmspe_post]]),
               "ratio": np.array([[ratio]]),
               "placebop": np.array([[placebo_p]]),
               "npre": np.array([[float(t0 - 1)]]),
               "npost": np.array([[float(T - t0 + 1)]])}]])
        return multi_out(it, [w.reshape(-1, 1), stats])

    return {
        "synthcontrol": (
            synthcontrol,
            "[w, stats] = synthcontrol(Y, t0)\n"
            "کنترل مصنوعی: ستون نخست Y واحد درمان‌شده و بقیه "
            "اهداکنندگان‌اند و t0 نخستین دورهٔ درمان (یک‌مبنا) "
            "است. وزن‌های w نامنفی و با مجموع یک چنان برگزیده "
            "می‌شوند که شکاف پیش از درمان کمینه شود؛ stats مسیر "
            "شکاف، اثر متوسط پس از درمان، RMSPE پیش و پس و نسبتشان "
            "و p جایگشتی پلاسیبو (هر اهداکننده یک بار شبه‌درمان‌شده) "
            "را دارد.\n"
            "مثال: [w, stats] = synthcontrol([sin((1:30)') + 2, "
            "sin((1:30)'), cos((1:30)')], 21)",
            (2, 2), "مالی و اقتصادسنجی"),
    }
