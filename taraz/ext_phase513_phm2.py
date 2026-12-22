"""Phase 513: PHM remaining-life prediction (phm2).

Companion to phm (which fits): given a fitted Weibull proportional-
hazards model, current age and covariates, predict remaining useful
life.  Covariates may drift linearly with time (a worsening health
indicator), in which case the cumulative hazard is integrated
numerically; a sufficiently improving indicator makes the RUL
distribution defective (positive chance of never failing), which is
reported honestly as Inf quantiles and a survival floor.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _vec(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"phm2: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a) or a.ndim != 2 or min(a.shape) != 1 \
                or a.size == 0:
            raise EvalError(f"phm2: {what} باید بردار ناتهی حقیقی باشد")
        a = np.asarray(a, dtype=float).ravel()
        if not np.all(np.isfinite(a)):
            raise EvalError(f"phm2: {what} نباید NaN یا Inf داشته باشد")
        return a

    def phm2(it, a):
        if not 5 <= len(a) <= 6:
            raise EvalError(
                "phm2 پنج یا شش ورودی می‌خواهد: [rulMedian, summary, "
                "table] = phm2(beta, eta, gamma, z, age, drift)")
        beta_v = _vec(a[0], "beta (شکل پایهٔ وایبول)")
        eta_v = _vec(a[1], "eta (مقیاس پایهٔ وایبول)")
        gamma = _vec(a[2], "gamma (ضرایب مخاطرهٔ متناسب)")
        z = _vec(a[3], "z (هم‌پراش‌های کنونی)")
        age_v = _vec(a[4], "age (سن کنونی واحد)")
        if beta_v.size != 1 or beta_v[0] <= 0:
            raise EvalError("phm2: beta اسکالر مثبت است")
        if eta_v.size != 1 or eta_v[0] <= 0:
            raise EvalError("phm2: eta اسکالر مثبت است")
        if age_v.size != 1 or age_v[0] < 0:
            raise EvalError("phm2: age سن نامنفی کنونی است")
        beta, eta, age = float(beta_v[0]), float(eta_v[0]), float(age_v[0])
        if gamma.size != z.size or gamma.size > 20:
            raise EvalError(
                "phm2: gamma و z هم‌اندازه و حداکثر 20 عضوی‌اند")
        drift = np.zeros_like(z)
        if len(a) == 6:
            drift = _vec(a[5], "drift (نرخ تغییر هم‌پراش‌ها)")
            if drift.size == 1:
                drift = np.full(z.size, drift[0])
            if drift.size != z.size:
                raise EvalError(
                    "phm2: drift اسکالر یا هم‌اندازهٔ z است")
        lin0 = float(gamma @ z)
        lin_drift = float(gamma @ drift)
        if lin0 > 700:
            raise EvalError("phm2: نمرهٔ خطر exp(gamma*z) سرریز می‌کند")

        def hazard(s):
            t = age + s
            if t <= 0:
                return math.inf if beta < 1 else (
                    1.0 / eta * math.exp(lin0) if beta == 1 else 0.0)
            # Cap the exponent away from s=0: beyond it the hazard
            # is so large that only its sign against any target
            # matters, and exp would overflow in quadrature.
            exponent = lin0 if s == 0 else min(
                lin0 + lin_drift * s, 100.0)
            return (beta / eta) * (t / eta) ** (beta - 1.0) \
                * math.exp(exponent)

        from scipy.integrate import quad

        def cum_hazard(s):
            if s <= 0:
                return 0.0
            if lin_drift == 0.0:
                return math.exp(lin0) * (((age + s) / eta) ** beta
                                         - (age / eta) ** beta)
            val, _ = quad(hazard, 0.0, s, epsabs=1e-12, epsrel=1e-10,
                          limit=200)
            return val

        # Defective case: total future hazard finite.
        if lin_drift < 0:
            h_inf, _ = quad(hazard, 0.0, math.inf, epsabs=1e-12,
                            epsrel=1e-10, limit=200)
            survival_floor = math.exp(-h_inf)
        else:
            h_inf = math.inf
            survival_floor = 0.0

        def quantile(q):
            target = -math.log(1.0 - q)
            if target >= h_inf:
                return math.inf
            lo, hi = 0.0, max(eta, age, 1.0)
            while cum_hazard(hi) < target:
                hi *= 2.0
                if hi > 1e18:
                    return math.inf
            for _ in range(100):
                mid = 0.5 * (lo + hi)
                if cum_hazard(mid) < target:
                    lo = mid
                else:
                    hi = mid
            return 0.5 * (lo + hi)

        probs = np.array([0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
        quantiles = np.array([quantile(q) for q in probs])
        table = np.column_stack([probs, quantiles])
        if survival_floor > 0:
            mean_rul = math.inf
        else:
            # Integrate to where survival is e^-35; the omitted tail
            # is far below print precision.
            upper = quantile(1.0 - math.exp(-35.0))
            mean_rul, _ = quad(
                lambda s: math.exp(-cum_hazard(s)), 0.0, upper,
                epsabs=1e-10, epsrel=1e-9, limit=200)
        fields = ["rulMedian", "rulMean", "rulB10", "rul90",
                  "hazardNow", "survivalFloor", "riskScore", "age"]
        vals = [float(quantiles[2]), float(mean_rul),
                float(quantiles[0]), float(quantiles[4]),
                float(hazard(0.0)), float(survival_floor),
                math.exp(lin0), age]
        summary = H["StructArray"](
            fields, [[{f: np.array([[v]]) for f, v in zip(fields, vals)}]])
        return H["multi_out"](it, [np.array([[quantiles[2]]]), summary,
                                   table])

    help_text = (
        "[rulMedian, summary, table] = phm2(beta, eta, gamma, z, "
        "age, drift)\n"
        "پیش‌بینی عمر باقی‌مانده از مدل مخاطرهٔ متناسب برازش‌شده با "
        "phm: پایهٔ وایبول (beta,eta)، ضرایب gamma، هم‌پراش کنونی z "
        "و سن کنونی age؛ drift نرخ تغییر خطی هم‌پراش‌هاست (شاخص "
        "سلامت رو به وخامت) و با آن مخاطرهٔ انباشته عددی انتگرال "
        "گرفته می‌شود. summary میانه و میانگین و B10 و چندک 90 درصد "
        "عمر باقی‌مانده، نرخ خرابی کنونی و نمرهٔ خطر exp(gamma*z) را "
        "دارد و table چندک‌های عمر باقی‌مانده است. اگر شاخص چنان "
        "بهبود یابد که احتمال هرگز خراب‌نشدن مثبت شود، کف بقا "
        "survivalFloor و چندک‌های دست‌نیافتنی Inf گزارش می‌شوند.\n"
        "مثال: [r, s] = phm2(2, 5000, 0.8, 0.5, 2000)")
    return {"phm2": (phm2, help_text, (-1, 3),
                     "جعبه‌ابزار مهندسی صنایع")}
