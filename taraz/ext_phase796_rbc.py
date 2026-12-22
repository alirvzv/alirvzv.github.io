"""Phase 796: simple RBC DSGE, log-linear solution.

[irf, stats] = rbc(alpha, beta, delta, rho, sigma, T)
    Fixed-labour RBC: y = a + alpha k, Euler with log utility,
    resource constraint, k' = (1-delta) k + delta i, technology
    a' = rho a.  Solved by undetermined coefficients (the stable
    root of the policy quadratic).  irf is T x 6 [a y c i k r] in
    log deviations from steady state after a one-sigma technology
    shock, k predetermined (k = 0 on impact).  All arguments
    optional from the right; defaults alpha=.33, beta=.99,
    delta=.025, rho=.95, sigma=.01, T=40.  stats: steady-state
    levels K Y C I R and policy coefficients.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def rbc(it, a):
        if len(a) > 6:
            raise EvalError("rbc حداکثر شش ورودی می‌خواهد: "
                            "[irf, stats] = rbc(alpha, beta, delta, "
                            "rho, sigma, T)")
        vals = [0.33, 0.99, 0.025, 0.95, 0.01, 40]
        for i, v in enumerate(a):
            vals[i] = float(H["scalar"](v))
        alpha, beta, delta, rho, sigma, T = vals
        if not 0 < alpha < 1:
            raise EvalError("rbc: alpha سهم سرمایه و میان صفر و یک است")
        if not 0 < beta < 1:
            raise EvalError("rbc: beta عامل تنزیل و میان صفر و یک است")
        if not 0 < delta <= 1:
            raise EvalError("rbc: delta نرخ استهلاک و در (0,1] است")
        if not -1 < rho < 1:
            raise EvalError("rbc: rho ماندگاری شوک و در (-1,1) است")
        if not sigma > 0:
            raise EvalError("rbc: sigma انحراف معیار شوک و مثبت است")
        if T != int(T) or not 1 <= T <= 1000:
            raise EvalError("rbc: T شمار دوره‌ها و عدد صحیح میان ۱ و "
                            "۱۰۰۰ است")
        T = int(T)
        # steady state (A = L = 1)
        R = 1.0 / beta
        mpk = R - 1 + delta
        K = (alpha / mpk) ** (1.0 / (1.0 - alpha))
        Y = K ** alpha
        I = delta * K
        C = Y - I
        if C <= 0:
            raise EvalError("rbc: با این پارامترها مصرف پایا مثبت "
                            "نیست")
        sc, si = C / Y, I / Y
        # policy: c = eta_k k + eta_a a ; k' = phi_k k + phi_a a
        # resource: phi_k = A - B eta_k, phi_a = Cc - B eta_a
        B = delta * sc / si
        A = delta * alpha / si + (1 - delta)
        Cc = delta / si
        psi = beta * mpk          # Euler weight on MPK deviation
        # Euler, k coefficient: eta_k (phi_k - 1) = psi (alpha-1) phi_k
        # with phi_k = A - B eta_k  ->  quadratic in eta_k
        # -B e^2 + (A-1) e = psi(alpha-1)(A - B e)
        qa = -B
        qb = (A - 1) + psi * (alpha - 1) * B
        qc = -psi * (alpha - 1) * A
        disc = qb ** 2 - 4 * qa * qc
        if disc < 0:
            raise EvalError("rbc: حل پایدار خطی‌شده وجود ندارد")
        roots = [(-qb + np.sqrt(disc)) / (2 * qa),
                 (-qb - np.sqrt(disc)) / (2 * qa)]
        chosen = None
        for e in roots:
            phi = A - B * e
            if abs(phi) < 1 and e > 0:
                chosen = (e, phi)
                break
        if chosen is None:
            raise EvalError("rbc: ریشهٔ پایدار با eta_k مثبت یافت نشد")
        eta_k, phi_k = chosen
        # Euler, a coefficient:
        # eta_k phi_a + eta_a (rho-1) = psi rho + psi(alpha-1) phi_a
        # phi_a = Cc - B eta_a
        num = psi * rho + psi * (alpha - 1) * Cc - eta_k * Cc
        den = (rho - 1) - B * eta_k + psi * (alpha - 1) * B
        if abs(den) < 1e-14:
            raise EvalError("rbc: حل برای eta_a تکین است")
        eta_a = num / den
        phi_a = Cc - B * eta_a
        # impulse response to a0 = sigma, k0 = 0
        irf = np.empty((T, 6))
        k_t, a_t = 0.0, sigma
        for t in range(T):
            y_t = a_t + alpha * k_t
            c_t = eta_k * k_t + eta_a * a_t
            k_next = phi_k * k_t + phi_a * a_t
            i_t = (k_next - (1 - delta) * k_t) / delta
            r_t = a_t + (alpha - 1) * k_t
            irf[t] = [a_t, y_t, c_t, i_t, k_t, r_t]
            k_t, a_t = k_next, rho * a_t
        stats = StructArray(
            ["K", "Y", "C", "I", "R", "etak", "etaa", "phik", "phia",
             "sharec", "sharei"],
            [[{"K": np.array([[K]]), "Y": np.array([[Y]]),
               "C": np.array([[C]]), "I": np.array([[I]]),
               "R": np.array([[R]]), "etak": np.array([[eta_k]]),
               "etaa": np.array([[eta_a]]),
               "phik": np.array([[phi_k]]),
               "phia": np.array([[phi_a]]),
               "sharec": np.array([[sc]]),
               "sharei": np.array([[si]])}]])
        return multi_out(it, [irf, stats])

    return {
        "rbc": (rbc,
                "[irf, stats] = rbc(alpha, beta, delta, rho, sigma, T)\n"
                "مدل DSGE چرخهٔ تجاری حقیقی ساده با نیروی کار ثابت، "
                "حل‌شده با خطی‌سازی لگاریتمی و ضرایب نامعین (ریشهٔ "
                "پایدار). irf ماتریس T×6 از انحراف لگاریتمی "
                "[a y c i k r] پس از شوک فناوری یک‌سیگماست و سرمایه "
                "در لحظهٔ شوک از پیش تعیین‌شده است (k=0). همهٔ "
                "ورودی‌ها از راست اختیاری‌اند؛ پیش‌فرض‌ها "
                "alpha=0.33 و beta=0.99 و delta=0.025 و rho=0.95 و "
                "sigma=0.01 و T=40. stats سطح‌های حالت پایا و ضرایب "
                "سیاست را دارد.\n"
                "مثال: [irf, stats] = rbc(0.33, 0.99, 0.025, 0.95, "
                "0.01, 20)",
                (6, 2), "مالی و اقتصادسنجی"),
    }
