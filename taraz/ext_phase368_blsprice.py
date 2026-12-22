"""Phase 368: Black-Scholes prices, Greeks and implied volatility.

blsprice/blsdelta/blsgamma/blsvega/blstheta/blsrho follow the MATLAB
Financial Toolbox signatures (S, K, r, T, sigma, q); inputs broadcast.
Vega is per 1.00 volatility, theta per year, rho per 1.00 rate.
impvol(price, S, K, r, T, q, 'call'|'put') inverts by bisection.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]

    def ncdf(x):
        return 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))

    def inputs(a, name, need=5):
        if len(a) not in (need, need + 1):
            raise EvalError(f"{name} {need} یا {need + 1} ورودی می‌خواهد: "
                            f"[call, put] = {name}(S, K, r, T, sigma, q)")
        vals = []
        for i, what in enumerate(("قیمت دارایی S", "قیمت اعمال K",
                                  "نرخ بهره r", "زمان تا سررسید T",
                                  "نوسان sigma", "بازده سود q")):
            if i < len(a):
                try:
                    v = np.asarray(H["as_array"](a[i]), dtype=float)
                except Exception:
                    raise EvalError(f"{name}: {what} باید عددی باشد") \
                        from None
                if not np.all(np.isfinite(v)):
                    raise EvalError(f"{name}: {what} نباید NaN یا Inf باشد")
                vals.append(v)
            else:
                vals.append(np.array([[0.0]]))
        try:
            S, K, r, T, sig, q = np.broadcast_arrays(*vals)
        except ValueError:
            raise EvalError(f"{name}: اندازهٔ ورودی‌ها با هم نمی‌خواند") \
                from None
        if np.any(S <= 0) or np.any(K <= 0):
            raise EvalError(f"{name}: S و K باید مثبت باشند")
        if np.any(T < 0) or np.any(sig < 0):
            raise EvalError(f"{name}: T و sigma نامنفی‌اند")
        return [np.array(v, dtype=float) for v in (S, K, r, T, sig, q)]

    def d1d2(S, K, r, T, sig, q):
        # T=0 or sigma=0: degenerate, handled by callers via masks
        vol_sqrt = sig * np.sqrt(np.maximum(T, 1e-300))
        d1 = (np.log(S / K) + (r - q + 0.5 * sig ** 2) * T) \
            / np.maximum(vol_sqrt, 1e-300)
        return d1, d1 - vol_sqrt

    def price_pair(S, K, r, T, sig, q):
        d1, d2 = d1d2(S, K, r, T, sig, q)
        call = S * np.exp(-q * T) * ncdf(d1) \
            - K * np.exp(-r * T) * ncdf(d2)
        put = K * np.exp(-r * T) * ncdf(-d2) \
            - S * np.exp(-q * T) * ncdf(-d1)
        flat = (T == 0) | (sig == 0)
        if np.any(flat):
            fwd_call = np.maximum(S * np.exp(-q * T)
                                  - K * np.exp(-r * T), 0)
            fwd_put = np.maximum(K * np.exp(-r * T)
                                 - S * np.exp(-q * T), 0)
            call = np.where(flat, fwd_call, call)
            put = np.where(flat, fwd_put, put)
        return call, put

    def blsprice(it, a):
        call, put = price_pair(*inputs(a, "blsprice"))
        return multi_out(it, [call, put])

    def greek(kind):
        name = "bls" + kind

        def fn(it, a):
            S, K, r, T, sig, q = inputs(a, name)
            if np.any(T == 0) or np.any(sig == 0):
                raise EvalError(f"{name}: یونانی در T=0 یا sigma=0 "
                                "تعریف نشده است")
            d1, d2 = d1d2(S, K, r, T, sig, q)
            pdf = np.exp(-0.5 * d1 ** 2) / math.sqrt(2 * math.pi)
            eq, er = np.exp(-q * T), np.exp(-r * T)
            if kind == "delta":
                return multi_out(it, [eq * ncdf(d1),
                                      -eq * ncdf(-d1)])
            if kind == "gamma":
                g = eq * pdf / (S * sig * np.sqrt(T))
                return multi_out(it, [g, g.copy()])
            if kind == "vega":
                v = S * eq * pdf * np.sqrt(T)
                return multi_out(it, [v, v.copy()])
            if kind == "theta":
                base = -S * eq * pdf * sig / (2 * np.sqrt(T))
                call = base - r * K * er * ncdf(d2) + q * S * eq * ncdf(d1)
                put = base + r * K * er * ncdf(-d2) - q * S * eq * ncdf(-d1)
                return multi_out(it, [call, put])
            # rho
            return multi_out(it, [K * T * er * ncdf(d2),
                                  -K * T * er * ncdf(-d2)])
        return fn

    def impvol(it, a):
        if len(a) not in (5, 6, 7):
            raise EvalError("impvol پنج تا هفت ورودی می‌خواهد: "
                            "sig = impvol(price, S, K, r, T, q, 'call')")
        kind = "call"
        args = list(a)
        if len(a) == 7 or (len(a) == 6 and H["text_of"](a[5]) is not None):
            t = H["text_of"](a[-1])
            if t is None or t.strip().lower() not in ("call", "put"):
                raise EvalError("impvol: نوع گزینه 'call' یا 'put' است")
            kind = t.strip().lower()
            args = list(a[:-1])
        try:
            price = float(H["scalar"](args[0]))
        except EvalError:
            raise EvalError("impvol: قیمت گزینه باید اسکالر باشد") \
                from None
        rest = args[1:]  # S, K, r, T [, q]; sigma is the unknown
        S, K, r, T, _, q = [float(v.ravel()[0]) for v in
                            inputs(rest[:4] + [np.array([[0.2]])]
                                   + rest[4:], "impvol")]
        if T <= 0:
            raise EvalError("impvol: T باید مثبت باشد")
        lo_price, _ = price_pair(np.array([[S]]), np.array([[K]]),
                                 np.array([[r]]), np.array([[T]]),
                                 np.array([[0.0]]), np.array([[q]]))
        hi_price = S * math.exp(-q * T) if kind == "call" \
            else K * math.exp(-r * T)
        floor = float(lo_price[0, 0]) if kind == "call" else \
            max(K * math.exp(-r * T) - S * math.exp(-q * T), 0.0)
        if not floor - 1e-12 <= price <= hi_price + 1e-12:
            raise EvalError("impvol: قیمت بیرون بازهٔ بدون آربیتراژ است؛ "
                            "نوسان ضمنی ندارد")
        lo, hi = 1e-9, 5.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            c, p = price_pair(np.array([[S]]), np.array([[K]]),
                              np.array([[r]]), np.array([[T]]),
                              np.array([[mid]]), np.array([[q]]))
            val = float((c if kind == "call" else p)[0, 0])
            if val < price:
                lo = mid
            else:
                hi = mid
        return np.array([[0.5 * (lo + hi)]])

    cat = "مالی و اقتصادسنجی"
    sig_line = "[call, put] = %s(S, K, r, T, sigma, q)\n"
    tail = ("S قیمت دارایی، K قیمت اعمال، r نرخ بدون ریسک، T سال تا "
            "سررسید، sigma نوسان سالانه و q بازده سود (پیش‌فرض صفر)؛ "
            "ورودی‌ها برودکست می‌شوند.\n")
    return {
        "blsprice": (blsprice, sig_line % "blsprice"
                     + "قیمت بلک-شولز اختیار خرید و فروش اروپایی. " + tail
                     + "مثال: [c, p] = blsprice(100, 100, 0.05, 1, 0.2)",
                     (-1, 2), cat),
        "blsdelta": (greek("delta"), sig_line % "blsdelta"
                     + "دلتای بلک-شولز (حساسیت به S) برای خرید و فروش. "
                     + tail
                     + "مثال: [dc, dp] = blsdelta(100, 100, 0.05, 1, 0.2)",
                     (-1, 2), cat),
        "blsgamma": (greek("gamma"), sig_line % "blsgamma"
                     + "گامای بلک-شولز؛ برای خرید و فروش یکسان است. " + tail
                     + "مثال: [g, ~] = blsgamma(100, 100, 0.05, 1, 0.2)",
                     (-1, 2), cat),
        "blsvega": (greek("vega"), sig_line % "blsvega"
                    + "وگای بلک-شولز به ازای 1.00 تغییر sigma؛ برای خرید و "
                    "فروش یکسان است. " + tail
                    + "مثال: [v, ~] = blsvega(100, 100, 0.05, 1, 0.2)",
                    (-1, 2), cat),
        "blstheta": (greek("theta"), sig_line % "blstheta"
                     + "تتای بلک-شولز به ازای یک سال گذر زمان. " + tail
                     + "مثال: [tc, tp] = blstheta(100, 100, 0.05, 1, 0.2)",
                     (-1, 2), cat),
        "blsrho": (greek("rho"), sig_line % "blsrho"
                   + "روی بلک-شولز به ازای 1.00 تغییر r. " + tail
                   + "مثال: [rc, rp] = blsrho(100, 100, 0.05, 1, 0.2)",
                   (-1, 2), cat),
        "impvol": (impvol,
                   "sig = impvol(price, S, K, r, T, q, 'call')\n"
                   "نوسان ضمنی از قیمت بازار گزینه با دوبخشی؛ q پیش‌فرض صفر "
                   "و نوع پیش‌فرض 'call' است. قیمت بیرون بازهٔ بدون "
                   "آربیتراژ خطاست.\n"
                   "مثال: sig = impvol(10.4506, 100, 100, 0.05, 1)",
                   (-1, 1), cat),
    }
