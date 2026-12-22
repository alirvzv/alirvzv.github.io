"""Phase 772: mcoption -- Monte Carlo option pricing with variance
reduction: antithetic variates plus a control variate.

The estimator pairs each normal draw z with -z (antithetic) and
uses the discounted terminal spot exp(-rT)*S_T, whose risk-neutral
expectation is S*exp(-qT), as a control with the sample-optimal
coefficient.  info reports the plain, antithetic and control
estimates with their standard errors so the variance reduction is
measured, not asserted.  The seed is explicit and fixed by default,
so every call is reproducible.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def scalar(v, name):
        try:
            x = float(H["scalar"](v))
        except (EvalError, TypeError, ValueError):
            raise EvalError(f"mcoption: {name} اسکالر عددی است") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"mcoption: {name} متناهی است")
        return x

    def mcoption(it, a):
        if not 5 <= len(a) <= 9:
            raise EvalError(
                "mcoption پنج تا نه ورودی می‌خواهد: [price, info] = "
                "mcoption(S, K, T, r, sigma, 'call', nPaths, seed, q)")
        S = scalar(a[0], "S قیمت دارایی پایه")
        K = scalar(a[1], "K قیمت اعمال")
        T = scalar(a[2], "T زمان تا سررسید (سال)")
        r = scalar(a[3], "r نرخ بدون ریسک")
        sigma = scalar(a[4], "sigma نوسان")
        kind, n_paths, seed, q = "call", 100000, 42, 0.0
        numbers = []
        for v in a[5:]:
            t = H["text_of"](v)
            if t is not None:
                if t.strip().lower() not in ("call", "put"):
                    raise EvalError(
                        "mcoption: نوع اختیار 'call' یا 'put' است")
                kind = t.strip().lower()
            else:
                numbers.append(scalar(v, "nPaths یا seed یا q"))
        if len(numbers) >= 1:
            if numbers[0] != int(numbers[0]) or numbers[0] < 100:
                raise EvalError(
                    "mcoption: nPaths عدد صحیح دست‌کم ۱۰۰ است")
            n_paths = int(numbers[0])
        if len(numbers) >= 2:
            if numbers[1] != int(numbers[1]) or numbers[1] < 0:
                raise EvalError(
                    "mcoption: seed عدد صحیح نامنفی است")
            seed = int(numbers[1])
        if len(numbers) >= 3:
            q = numbers[2]
        if len(numbers) > 3:
            raise EvalError("mcoption: ورودی عددی اضافی داده شد")
        if S <= 0 or K <= 0:
            raise EvalError("mcoption: S و K مثبت‌اند")
        if T <= 0:
            raise EvalError("mcoption: T مثبت است (سال)")
        if sigma <= 0:
            raise EvalError("mcoption: sigma مثبت است")
        if n_paths > 2000000:
            raise EvalError("mcoption: nPaths حداکثر ۲۰۰۰۰۰۰ است")
        if n_paths % 2:
            n_paths += 1
        half = n_paths // 2
        rng = np.random.default_rng(seed)
        z = rng.standard_normal(half)
        drift = (r - q - 0.5 * sigma ** 2) * T
        vol = sigma * math.sqrt(T)
        disc = math.exp(-r * T)
        spot_up = S * np.exp(drift + vol * z)
        spot_dn = S * np.exp(drift - vol * z)
        if kind == "call":
            pay_up = np.maximum(spot_up - K, 0.0)
            pay_dn = np.maximum(spot_dn - K, 0.0)
        else:
            pay_up = np.maximum(K - spot_up, 0.0)
            pay_dn = np.maximum(K - spot_dn, 0.0)
        plain = disc * pay_up
        antithetic = 0.5 * disc * (pay_up + pay_dn)
        control = 0.5 * disc * (spot_up + spot_dn)
        control_mean = S * math.exp(-q * T)
        cov = float(np.cov(antithetic, control, ddof=1)[0, 1])
        var_c = float(np.var(control, ddof=1))
        beta = cov / var_c if var_c > 0 else 0.0
        adjusted = antithetic - beta * (control - control_mean)
        price = float(adjusted.mean())
        se = float(adjusted.std(ddof=1) / math.sqrt(half))
        se_plain = float(plain.std(ddof=1) / math.sqrt(half))
        se_anti = float(antithetic.std(ddof=1) / math.sqrt(half))
        fields = ["plainPrice", "antitheticPrice", "stdErr",
                  "plainStdErr", "antitheticStdErr",
                  "varianceReduction", "controlBeta", "nPaths",
                  "seed", "kind"]
        row = {
            "plainPrice": num(plain.mean()),
            "antitheticPrice": num(antithetic.mean()),
            "stdErr": num(se), "plainStdErr": num(se_plain),
            "antitheticStdErr": num(se_anti),
            "varianceReduction": num(
                (se_plain / se) ** 2 if se > 0 else 0.0),
            "controlBeta": num(beta), "nPaths": num(n_paths),
            "seed": num(seed), "kind": kind,
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(price), info])

    return {
        "mcoption": (
            mcoption,
            "[price, info] = mcoption(S, K, T, r, sigma, 'call', "
            "nPaths, seed, q)\n"
            "قیمت اختیار اروپایی با مونت‌کارلو و دو کاهش واریانس "
            "هم‌زمان: متغیر پادمتقارن (هر قرعهٔ نرمال z با ‎-z جفت "
            "می‌شود) و متغیر کنترل قیمت تنزیل‌شدهٔ سررسید با "
            "امید ریاضی معلوم S*exp(-q*T) و ضریب بهینهٔ نمونه‌ای. "
            "پیش‌فرض‌ها: 'call'، ‏nPaths=100000 مسیر، seed=42 ثابت "
            "و q=0؛ پس هر فراخوانی بازتولیدپذیر است. info برآورد "
            "ساده و پادمتقارن، خطای معیار هر سه برآورد و نسبت کاهش "
            "واریانس نسبت به برآورد ساده را می‌دهد.\n"
            "مثال: [price, info] = mcoption(100, 100, 1, 0.05, "
            "0.2, 'call', 200000, 42)",
            (-1, 2), "مالی و اقتصادسنجی"),
    }
