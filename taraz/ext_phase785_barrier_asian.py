"""Phase 785: barrieropt and asianopt -- exotic options.

barrieropt: continuously monitored single-barrier options by the
Reiner-Rubinstein closed forms (the A/B/C/D decomposition);
knock-in plus knock-out equals the vanilla price by construction
and info reports both legs.  asianopt: arithmetic-average Asian
option by Turnbull-Wakeman moment matching, with the exact
geometric-average price (discrete monitoring) reported alongside
as a lower bound and control.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def scalar(v, name, fn):
        try:
            x = float(H["scalar"](v))
        except (EvalError, TypeError, ValueError):
            raise EvalError(f"{fn}: {name} اسکالر عددی است") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"{fn}: {name} متناهی است")
        return x

    def ncdf(x):
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    def vanilla(S, K, T, r, sigma, kind):
        d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) \
            / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        if kind == "call":
            return S * ncdf(d1) - K * math.exp(-r * T) * ncdf(d2)
        return K * math.exp(-r * T) * ncdf(-d2) - S * ncdf(-d1)

    def base_params(a, fn, extra):
        S = scalar(a[0], "S قیمت دارایی پایه", fn)
        K = scalar(a[1], "K قیمت اعمال", fn)
        T = scalar(a[2], "T زمان تا سررسید (سال)", fn)
        r = scalar(a[3], "r نرخ بدون ریسک", fn)
        sigma = scalar(a[4], "sigma نوسان", fn)
        if S <= 0 or K <= 0:
            raise EvalError(f"{fn}: S و K مثبت‌اند")
        if T <= 0:
            raise EvalError(f"{fn}: T مثبت است (سال)")
        if sigma <= 0:
            raise EvalError(f"{fn}: sigma مثبت است")
        return S, K, T, r, sigma

    def barrieropt(it, a):
        if not 6 <= len(a) <= 8:
            raise EvalError(
                "barrieropt شش تا هشت ورودی می‌خواهد: [price, info] "
                "= barrieropt(S, K, T, r, sigma, barrier, 'call', "
                "'downout')")
        S, K, T, r, sigma = base_params(a, "barrieropt", 6)
        barrier = scalar(a[5], "barrier سطح مانع", "barrieropt")
        if barrier <= 0:
            raise EvalError("barrieropt: barrier مثبت است")
        kind, typ = "call", "downout"
        for v in a[6:]:
            t = H["text_of"](v)
            if t is None:
                raise EvalError(
                    "barrieropt: گزینه‌ها متنی‌اند: 'call'/'put' و "
                    "'downout'/'downin'/'upout'/'upin'")
            t = t.strip().lower().replace("-", "").replace("_", "")
            if t in ("call", "put"):
                kind = t
            elif t in ("downout", "downin", "upout", "upin"):
                typ = t
            else:
                raise EvalError(
                    "barrieropt: گزینه‌ها 'call'/'put' و "
                    "'downout'/'downin'/'upout'/'upin' هستند")
        if typ.startswith("down") and barrier >= S:
            raise EvalError(
                "barrieropt: مانع پایین باید زیر قیمت کنونی باشد")
        if typ.startswith("up") and barrier <= S:
            raise EvalError(
                "barrieropt: مانع بالا باید بالای قیمت کنونی باشد")
        phi = 1.0 if kind == "call" else -1.0
        eta = 1.0 if typ.startswith("down") else -1.0
        mu = (r - 0.5 * sigma ** 2) / sigma ** 2
        sq = sigma * math.sqrt(T)
        x1 = math.log(S / K) / sq + (1.0 + mu) * sq
        x2 = math.log(S / barrier) / sq + (1.0 + mu) * sq
        y1 = math.log(barrier ** 2 / (S * K)) / sq + (1.0 + mu) * sq
        y2 = math.log(barrier / S) / sq + (1.0 + mu) * sq
        disc = math.exp(-r * T)
        ratio = barrier / S
        A = phi * S * ncdf(phi * x1) \
            - phi * K * disc * ncdf(phi * x1 - phi * sq)
        B = phi * S * ncdf(phi * x2) \
            - phi * K * disc * ncdf(phi * x2 - phi * sq)
        C = phi * S * ratio ** (2.0 * (mu + 1.0)) * ncdf(eta * y1) \
            - phi * K * disc * ratio ** (2.0 * mu) \
            * ncdf(eta * y1 - eta * sq)
        D = phi * S * ratio ** (2.0 * (mu + 1.0)) * ncdf(eta * y2) \
            - phi * K * disc * ratio ** (2.0 * mu) \
            * ncdf(eta * y2 - eta * sq)
        # Reiner-Rubinstein knock-in table (verified against
        # Brownian-bridge Monte Carlo for every branch); the
        # knock-out leg follows by in/out parity.  Branches where
        # the payoff region lies beyond the barrier knock in with
        # probability one conditional on any payoff, hence A.
        if typ.startswith("down"):
            if kind == "call":
                knock_in = C if barrier <= K else A - B + D
            else:
                knock_in = A if barrier >= K else B - C + D
        else:
            if kind == "call":
                knock_in = B - C + D if barrier >= K else A
            else:
                knock_in = C if barrier >= K else A - B + D
        van = vanilla(S, K, T, r, sigma, kind)
        knock_out = van - knock_in
        price = knock_in if typ.endswith("in") else knock_out
        price = max(price, 0.0)
        fields = ["vanillaPrice", "knockInPrice", "knockOutPrice",
                  "barrier", "kind", "type"]
        row = {
            "vanillaPrice": num(van),
            "knockInPrice": num(max(knock_in, 0.0)),
            "knockOutPrice": num(max(knock_out, 0.0)),
            "barrier": num(barrier), "kind": kind, "type": typ,
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(price), info])

    def asianopt(it, a):
        if not 5 <= len(a) <= 7:
            raise EvalError(
                "asianopt پنج تا هفت ورودی می‌خواهد: [price, info] "
                "= asianopt(S, K, T, r, sigma, 'call', nSteps)")
        S, K, T, r, sigma = base_params(a, "asianopt", 5)
        kind, n_steps = "call", 12
        for v in a[5:]:
            t = H["text_of"](v)
            if t is not None:
                if t.strip().lower() not in ("call", "put"):
                    raise EvalError(
                        "asianopt: نوع اختیار 'call' یا 'put' است")
                kind = t.strip().lower()
            else:
                x = scalar(v, "nSteps شمار پایش‌ها", "asianopt")
                if x != int(x) or not 1 <= x <= 10000:
                    raise EvalError(
                        "asianopt: nSteps عدد صحیح میان ۱ و "
                        "۱۰۰۰۰ است")
                n_steps = int(x)
        n = n_steps
        dt = T / n
        times = dt * np.arange(1, n + 1)
        # Arithmetic average moments (Turnbull-Wakeman).
        m1 = S * float(np.exp(r * times).mean())
        ti, tj = np.meshgrid(times, times, indexing="ij")
        m2 = S ** 2 * float(np.exp(
            r * (ti + tj) + sigma ** 2 * np.minimum(ti, tj)).mean())
        var_log = math.log(m2 / m1 ** 2)
        mean_log = math.log(m1) - 0.5 * var_log
        # Geometric average exact moments (discrete monitoring).
        g_mean_log = math.log(S) + (r - 0.5 * sigma ** 2) \
            * T * (n + 1) / (2.0 * n)
        g_var_log = sigma ** 2 * T * (n + 1) * (2 * n + 1) \
            / (6.0 * n * n)

        def lognormal_price(mean_log_, var_log_):
            sd = math.sqrt(var_log_)
            d1 = (mean_log_ - math.log(K) + var_log_) / sd
            d2 = d1 - sd
            fwd = math.exp(mean_log_ + 0.5 * var_log_)
            if kind == "call":
                return math.exp(-r * T) * (fwd * ncdf(d1)
                                           - K * ncdf(d2))
            return math.exp(-r * T) * (K * ncdf(-d2)
                                       - fwd * ncdf(-d1))

        price = lognormal_price(mean_log, var_log)
        geo_price = lognormal_price(g_mean_log, g_var_log)
        fields = ["geometricPrice", "vanillaPrice", "averageMean",
                  "averageVol", "nSteps", "kind"]
        row = {
            "geometricPrice": num(geo_price),
            "vanillaPrice": num(vanilla(S, K, T, r, sigma, kind)),
            "averageMean": num(m1),
            "averageVol": num(math.sqrt(var_log / T)),
            "nSteps": num(n), "kind": kind,
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(price), info])

    return {
        "barrieropt": (
            barrieropt,
            "[price, info] = barrieropt(S, K, T, r, sigma, "
            "barrier, 'call', 'downout')\n"
            "اختیار مانعی با پایش پیوسته و فرمول بستهٔ "
            "راینر–روبینشتاین (تجزیهٔ A/B/C/D): نوع‌ها 'downout' "
            "و 'downin' و 'upout' و 'upin' برای call و put. مانع "
            "پایین زیر قیمت کنونی و مانع بالا بالای آن است. info "
            "قیمت وانیل و هر دو پای knock-in و knock-out را "
            "می‌دهد که جمعشان قیمت وانیل است.\n"
            "مثال: [price, info] = barrieropt(100, 100, 1, 0.05, "
            "0.2, 90, 'call', 'downout')",
            (-1, 2), "مالی و اقتصادسنجی"),
        "asianopt": (
            asianopt,
            "[price, info] = asianopt(S, K, T, r, sigma, 'call', "
            "nSteps)\n"
            "اختیار آسیایی با میانگین حسابی قیمت در nSteps پایش "
            "هم‌فاصله (پیش‌فرض ۱۲) به روش تطبیق گشتاور "
            "ترنبول–ویکمن: دو گشتاور نخست میانگین دقیق‌اند و "
            "توزیع لگ‌نرمال بر آن‌ها سوار می‌شود. info قیمت دقیق "
            "میانگین هندسی (کران پایین و متغیر کنترل کلاسیک)، "
            "قیمت وانیل، امید ریاضی میانگین و نوسان ضمنی آن را "
            "می‌دهد.\n"
            "مثال: [price, info] = asianopt(100, 100, 1, 0.05, "
            "0.2, 'call', 12)",
            (-1, 2), "مالی و اقتصادسنجی"),
    }
