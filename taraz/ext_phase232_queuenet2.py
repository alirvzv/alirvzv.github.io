"""Phase 232: generalized closed queueing network (Gordon-Newell).

Exact product-form solution by Buzen's convolution algorithm, with
load-dependent service rates mu_i(n) = min(n, c_i) * mu_i for a node
with c_i parallel servers.  Visit ratios come from e = e*P.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"queuenet2: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"queuenet2: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"queuenet2: {what} باید ماتریس ناتهی باشد")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"queuenet2: {what} نباید NaN یا Inf داشته باشد")
        return a

    def _vec(v, what):
        a = _mat(v, what)
        if min(a.shape) != 1:
            raise EvalError(f"queuenet2: {what} باید بردار باشد")
        return a.ravel()

    def queuenet2(it, a):
        if len(a) not in (3, 4):
            raise EvalError(
                "queuenet2 سه یا چهار ورودی می‌خواهد: "
                "queuenet2(mu, P, N) یا queuenet2(mu, P, N, servers)")
        mu = _vec(a[0], "mu (نرخ خدمت هر گره)")
        if np.any(mu <= 0):
            raise EvalError("queuenet2: نرخ خدمت mu باید مثبت باشد")
        m = mu.size
        if m > 30:
            raise EvalError("queuenet2: شمار گره‌ها حداکثر 30 است")
        P = _mat(a[1], "P (ماتریس مسیریابی)")
        if P.shape != (m, m):
            raise EvalError(
                f"queuenet2: P باید {m}x{m} باشد، هم‌اندازهٔ mu")
        if np.any(P < -1e-12):
            raise EvalError("queuenet2: احتمال‌های مسیریابی منفی نمی‌شوند")
        P = np.maximum(P, 0.0)
        if not np.allclose(P.sum(axis=1), 1.0, atol=1e-8):
            raise EvalError(
                "queuenet2: مجموع هر سطر P باید 1 باشد (ماتریس تصادفی)")
        n_pop = _vec(a[2], "N (جمعیت بسته)")
        if n_pop.size != 1 or n_pop[0] != round(n_pop[0]) \
                or not 1 <= n_pop[0] <= 500:
            raise EvalError(
                "queuenet2: N جمعیت بسته عدد صحیح میان 1 و 500 است")
        N = int(n_pop[0])
        servers = np.ones(m)
        if len(a) == 4:
            servers = _vec(a[3], "servers (شمار خدمت‌دهندهٔ هر گره)")
            if servers.size != m or np.any(servers != np.round(servers)) \
                    or np.any(servers < 1):
                raise EvalError(
                    "queuenet2: servers بردار عدد صحیح مثبت هم‌اندازهٔ "
                    "mu است")
        # Visit ratios: e = e P with e[0] = 1.  Replace the first
        # balance equation by the normalisation.
        A = (np.eye(m) - P).T.copy()
        A[0, :] = 0.0
        A[0, 0] = 1.0
        rhs = np.zeros(m)
        rhs[0] = 1.0
        try:
            e = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            raise EvalError(
                "queuenet2: نسبت‌های بازدید یکتا نیستند؛ شبکه باید "
                "همبند (تحویل‌ناپذیر) باشد") from None
        if np.any(e < -1e-9) or not np.all(np.isfinite(e)):
            raise EvalError(
                "queuenet2: نسبت‌های بازدید منفی شدند؛ شبکه همبند نیست "
                "یا گره‌ای دست‌نیافتنی دارد")
        e = np.maximum(e, 0.0)
        # Node factors f_i(n), each scaled by its own maximum so the
        # convolution cannot overflow; every reported quantity is a
        # ratio in which the scale cancels, and logG carries the true
        # log normalising constant.
        factors = []
        log_scale = 0.0
        for i in range(m):
            n = np.arange(N + 1, dtype=float)
            # prod_{k=1..n} min(k, c) in log space.
            k = np.arange(1, N + 1, dtype=float)
            log_denom = np.concatenate(
                ([0.0], np.cumsum(np.log(np.minimum(k, servers[i])))))
            if e[i] == 0:
                log_f = np.full(N + 1, -np.inf)
                log_f[0] = 0.0
            else:
                log_f = n * np.log(e[i] / mu[i]) - log_denom
            shift = float(np.max(log_f))
            log_scale += shift
            factors.append(np.exp(log_f - shift))
        # Prefix/suffix convolutions give G and every G without node i.
        prefix = [np.array([1.0])]
        for f in factors:
            prefix.append(np.convolve(prefix[-1], f)[:N + 1])
        suffix = [None] * (m + 1)
        suffix[m] = np.array([1.0])
        for i in range(m - 1, -1, -1):
            suffix[i] = np.convolve(factors[i], suffix[i + 1])[:N + 1]
        G = prefix[m]
        if G[N] <= 0 or not np.isfinite(G[N]):
            raise EvalError("queuenet2: ثابت نرمال‌سازی صفر یا نامتناهی شد")
        log_g = float(np.log(G[N]) + log_scale)
        ratio = G[N - 1] / G[N] if N >= 1 else 0.0
        throughput = e * ratio
        mean_number = np.zeros(m)
        utilisation = np.zeros(m)
        for i in range(m):
            g_without = np.convolve(prefix[i], suffix[i + 1])[:N + 1]
            probs = factors[i] * g_without[::-1] / G[N]
            n = np.arange(N + 1, dtype=float)
            mean_number[i] = float(np.sum(n * probs))
            busy = float(np.sum(np.minimum(n, servers[i]) * probs))
            utilisation[i] = busy / servers[i]
        response = np.where(throughput > 0,
                            mean_number / np.maximum(throughput, 1e-300),
                            np.inf)
        table = np.column_stack([e, throughput, mean_number,
                                 utilisation, response])
        fields = ["logG", "population", "systemThroughput",
                  "totalMeanNumber", "numNodes"]
        summary = H["StructArray"](fields, [[{
            "logG": np.array([[log_g]]),
            "population": np.array([[float(N)]]),
            "systemThroughput": np.array([[float(throughput[0])]]),
            "totalMeanNumber": np.array([[float(mean_number.sum())]]),
            "numNodes": np.array([[float(m)]]),
        }]])
        return H["multi_out"](it, [table, summary])

    help_text = (
        "[table, summary] = queuenet2(mu, P, N)  یا  "
        "queuenet2(mu, P, N, servers)\n"
        "شبکهٔ صف بستهٔ گوردون-نیوول تعمیم‌یافته با جمعیت ثابت N، نرخ "
        "خدمت mu هر گره، ماتریس مسیریابی تصادفی P و شمار خدمت‌دهندهٔ "
        "موازی servers (پیش‌فرض یک)؛ حل دقیق ضرب‌فرم با الگوریتم پیچش "
        "بوزن و نرخ وابسته به بار min(n,c)*mu. ستون‌های table: نسبت "
        "بازدید (با e1=1)، توان عملیاتی، میانگین شمار مشتری، بهره‌برداری "
        "هر خدمت‌دهنده و زمان پاسخ میانگین (قانون لیتل). summary لگاریتم "
        "ثابت نرمال‌سازی و توان عملیاتی گرهٔ مرجع را دارد.\n"
        "مثال: [t, s] = queuenet2([1 1], [0 1; 1 0], 2)")
    return {"queuenet2": (queuenet2, help_text, (-1, 2),
                          "جعبه‌ابزار مهندسی صنایع")}
