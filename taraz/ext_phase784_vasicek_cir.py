"""Phase 784: vasicek and cir -- one-factor short-rate models.

Closed-form zero-coupon bond prices P = A(T)*exp(-B(T)*r0) for the
Vasicek (Gaussian, rates can go negative) and Cox-Ingersoll-Ross
(square-root, rates stay positive; the Feller condition
2*kappa*theta >= sigma^2 is reported) models, with the implied
continuously-compounded yield and the risk-neutral mean/variance
of the short rate at horizon T.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def params(a, name):
        if len(a) not in (5, 6):
            raise EvalError(
                f"{name} پنج یا شش ورودی می‌خواهد: [price, info] = "
                f"{name}(r0, kappa, theta, sigma, T, face)")
        vals = []
        labels = ("r0 نرخ کوتاه کنونی", "kappa سرعت بازگشت",
                  "theta نرخ بلندمدت", "sigma نوسان",
                  "T سررسید (سال)", "face ارزش اسمی")
        for v, label in zip(a, labels):
            try:
                x = float(H["scalar"](v))
            except (EvalError, TypeError, ValueError):
                raise EvalError(f"{name}: {label} اسکالر عددی است") \
                    from None
            if not math.isfinite(x):
                raise EvalError(f"{name}: {label} متناهی است")
            vals.append(x)
        r0, kappa, theta, sigma, T = vals[:5]
        face = vals[5] if len(vals) == 6 else 1.0
        if kappa <= 0:
            raise EvalError(f"{name}: kappa مثبت است")
        if sigma < 0:
            raise EvalError(f"{name}: sigma نامنفی است")
        if T <= 0:
            raise EvalError(f"{name}: T مثبت است (سال)")
        if face <= 0:
            raise EvalError(f"{name}: face مثبت است")
        return r0, kappa, theta, sigma, T, face

    def finish(it, price_unit, A, B, r0, kappa, theta, T, face,
               extra):
        price = face * price_unit
        yield_rate = -math.log(price_unit) / T
        mean_r = theta + (r0 - theta) * math.exp(-kappa * T)
        fields = ["yield", "A", "B", "meanRate", "varRate"] \
            + list(extra.keys())
        row = {
            "yield": num(yield_rate), "A": num(A), "B": num(B),
            "meanRate": num(mean_r),
            "varRate": num(extra.pop("varRate")),
        }
        for key, value in extra.items():
            row[key] = num(value)
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(price), info])

    def vasicek(it, a):
        r0, kappa, theta, sigma, T, face = params(a, "vasicek")
        B = (1.0 - math.exp(-kappa * T)) / kappa
        log_a = ((theta - sigma ** 2 / (2.0 * kappa ** 2))
                 * (B - T)
                 - sigma ** 2 * B ** 2 / (4.0 * kappa))
        A = math.exp(log_a)
        price_unit = A * math.exp(-B * r0)
        var_r = sigma ** 2 / (2.0 * kappa) \
            * (1.0 - math.exp(-2.0 * kappa * T))
        return finish(it, price_unit, A, B, r0, kappa, theta, T,
                      face, {"varRate": var_r})

    def cir(it, a):
        r0, kappa, theta, sigma, T, face = params(a, "cir")
        if r0 < 0 or theta < 0:
            raise EvalError(
                "cir: r0 و theta نامنفی‌اند (نرخ در CIR منفی "
                "نمی‌شود)")
        if sigma == 0.0:
            B = (1.0 - math.exp(-kappa * T)) / kappa
            log_a = theta * (B - T)
            A = math.exp(log_a)
            var_r = 0.0
        else:
            gamma = math.sqrt(kappa ** 2 + 2.0 * sigma ** 2)
            exp_gt = math.exp(gamma * T)
            denom = (kappa + gamma) * (exp_gt - 1.0) + 2.0 * gamma
            B = 2.0 * (exp_gt - 1.0) / denom
            A = (2.0 * gamma * math.exp(
                    0.5 * (kappa + gamma) * T) / denom) \
                ** (2.0 * kappa * theta / sigma ** 2)
            var_r = (r0 * sigma ** 2 / kappa
                     * (math.exp(-kappa * T)
                        - math.exp(-2.0 * kappa * T))
                     + theta * sigma ** 2 / (2.0 * kappa)
                     * (1.0 - math.exp(-kappa * T)) ** 2)
        price_unit = A * math.exp(-B * r0)
        feller = 1.0 if 2.0 * kappa * theta >= sigma ** 2 else 0.0
        return finish(it, price_unit, A, B, r0, kappa, theta, T,
                      face,
                      {"varRate": var_r, "fellerSatisfied": feller})

    return {
        "vasicek": (
            vasicek,
            "[price, info] = vasicek(r0, kappa, theta, sigma, T, "
            "face)\n"
            "قیمت اوراق بدون کوپن در مدل نرخ کوتاه واسیچک "
            "dr = kappa*(theta-r)*dt + sigma*dW به صورت بسته "
            "P = face*A(T)*exp(-B(T)*r0) با "
            "B = (1-exp(-kappa*T))/kappa. ‏face پیش‌فرض ۱ است. "
            "info بازده پیوستهٔ ضمنی، A و B، و میانگین و واریانس "
            "خنثی‌ریسک نرخ کوتاه در افق T را می‌دهد. نرخ در این "
            "مدل گاوسی می‌تواند منفی شود.\n"
            "مثال: [price, info] = vasicek(0.03, 0.5, 0.05, 0.01, "
            "5, 100)",
            (-1, 2), "مالی و اقتصادسنجی"),
        "cir": (
            cir,
            "[price, info] = cir(r0, kappa, theta, sigma, T, "
            "face)\n"
            "قیمت اوراق بدون کوپن در مدل کاکس–اینگرسول–راس "
            "dr = kappa*(theta-r)*dt + sigma*sqrt(r)*dW به صورت "
            "بسته P = face*A(T)*exp(-B(T)*r0)؛ نرخ همیشه نامنفی "
            "می‌ماند. ‏face پیش‌فرض ۱ است. info بازده پیوستهٔ "
            "ضمنی، A و B، میانگین و واریانس نرخ در افق T و "
            "برقراری شرط فلر 2*kappa*theta >= sigma^2 (دور ماندن "
            "از صفر) را می‌دهد.\n"
            "مثال: [price, info] = cir(0.03, 0.5, 0.05, 0.08, 5, "
            "100)",
            (-1, 2), "مالی و اقتصادسنجی"),
    }
