"""Phase 837: trialpower -- clinical trial sample size / power.

Two-arm parallel trial, equal allocation, normal approximation.
Proportions: n per group =
[z_{1-a/2} sqrt(2 pbar qbar) + z_power sqrt(p1q1+p2q2)]^2/(p1-p2)^2.
Means: n = 2 sigma^2 (z_{1-a/2}+z_power)^2 / delta^2.
Achieved power inverts the same formula at the rounded-up n.
"""
import math

from scipy.stats import norm


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def sc(v, name):
        try:
            x = float(H["scalar"](v))
        except Exception:
            raise EvalError(f"trialpower: {name} اسکالر عددی "
                            "است") from None
        if not math.isfinite(x):
            raise EvalError(f"trialpower: {name} متناهی است")
        return x

    def trialpower(it, a):
        mode = "proportion"
        args = list(a)
        if args and H["text_of"](args[0]) is not None:
            mode = H["text_of"](args[0]).strip().lower()
            args = args[1:]
            if mode not in ("proportion", "mean"):
                raise EvalError("trialpower: حالت یا 'proportion' "
                                "است یا 'mean'")
        if not 2 <= len(args) <= 4:
            raise EvalError("trialpower: [n, info] = "
                            "trialpower(p1, p2, alpha, power) یا "
                            "trialpower('mean', delta, sigma, "
                            "alpha, power)")
        alpha = sc(args[2], "alpha") if len(args) >= 3 else 0.05
        power = sc(args[3], "power") if len(args) == 4 else 0.8
        if not 0 < alpha < 1 or not 0 < power < 1:
            raise EvalError("trialpower: alpha و power میان 0 و "
                            "1 هستند")
        z_alpha = norm.ppf(1 - alpha / 2)
        z_power = norm.ppf(power)
        if mode == "proportion":
            p1 = sc(args[0], "p1")
            p2 = sc(args[1], "p2")
            if not 0 < p1 < 1 or not 0 < p2 < 1:
                raise EvalError("trialpower: p1 و p2 نسبت‌های "
                                "میان 0 و 1 هستند")
            if p1 == p2:
                raise EvalError("trialpower: p1 و p2 برابرند؛ "
                                "اثری برای کشف نیست")
            pbar = (p1 + p2) / 2
            var_null = 2 * pbar * (1 - pbar)
            var_alt = p1 * (1 - p1) + p2 * (1 - p2)
            n_exact = (z_alpha * math.sqrt(var_null)
                       + z_power * math.sqrt(var_alt)) ** 2 \
                / (p1 - p2) ** 2
            effect = 2 * (math.asin(math.sqrt(p1))
                          - math.asin(math.sqrt(p2)))

            def achieved(n):
                z = (math.sqrt(n) * abs(p1 - p2)
                     - z_alpha * math.sqrt(var_null)) \
                    / math.sqrt(var_alt)
                return float(norm.cdf(z))
        else:
            delta = sc(args[0], "delta")
            sigma = sc(args[1], "sigma")
            if delta == 0 or sigma <= 0:
                raise EvalError("trialpower: delta ناصفر و sigma "
                                "انحراف معیار مثبت است")
            n_exact = 2 * sigma ** 2 * (z_alpha + z_power) ** 2 \
                / delta ** 2
            effect = delta / sigma

            def achieved(n):
                return float(norm.cdf(
                    math.sqrt(n / 2) * abs(delta) / sigma
                    - z_alpha))

        n = int(math.ceil(n_exact))
        fields = ["nPerGroup", "totalN", "achievedPower",
                  "alpha", "targetPower", "effectSize", "mode"]
        row = {
            "nPerGroup": num(n),
            "totalN": num(2 * n),
            "achievedPower": num(achieved(n)),
            "alpha": num(alpha),
            "targetPower": num(power),
            "effectSize": num(effect),
            "mode": mode,
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(n), info])

    return {
        "trialpower": (
            trialpower,
            "[n, info] = trialpower(p1, p2, alpha, power)  یا  "
            "[n, info] = trialpower('mean', delta, sigma, alpha, "
            "power)\n"
            "حجم نمونهٔ کارآزمایی بالینی دوبازویی با تخصیص برابر "
            "و تقریب نرمال: برای نسبت‌های p1 و p2 یا اختلاف "
            "میانگین delta با انحراف معیار sigma؛ alpha پیش‌فرض "
            "0.05 و توان پیش‌فرض 0.8 است. خروجی n حجم هر گروه "
            "(گردشده به بالا) و info حجم کل، توان تحقق‌یافته در "
            "همین n و اندازهٔ اثر (h کوهن برای نسبت‌ها، d برای "
            "میانگین‌ها) را می‌دهد.\n"
            "مثال: [n, info] = trialpower(0.5, 0.6)",
            (-1, 2), "سلامت و اپیدمیولوژی"),
    }
