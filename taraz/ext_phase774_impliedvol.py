"""Phase 774: impliedvol -- implied-volatility smile across strikes.

Inverts Black-Scholes for a whole strike vector at once (bounded
bisection with a Newton polish), checks every price against the
no-arbitrage bounds before inverting, and fits the smile as a
quadratic in log-moneyness log(K/F).  impvol inverts one price;
impliedvol is the surface tool: vols per strike, the smile fit,
its residuals and the at-the-money interpolated vol.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vector(v, name):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(f"impliedvol: {name} بردار عددی است") \
                from None
        if arr.size == 0 or min(arr.shape) != 1:
            raise EvalError(f"impliedvol: {name} بردار ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"impliedvol: {name} متناهی است")
        return arr.ravel()

    def scalar(v, name):
        try:
            x = float(H["scalar"](v))
        except (EvalError, TypeError, ValueError):
            raise EvalError(f"impliedvol: {name} اسکالر عددی است") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"impliedvol: {name} متناهی است")
        return x

    def ncdf(x):
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    def bs_price(S, K, T, r, sigma, q, kind):
        if sigma <= 0:
            fwd = S * math.exp(-q * T) - K * math.exp(-r * T)
            return max(fwd, 0.0) if kind == "call" \
                else max(-fwd, 0.0)
        d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) \
            / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        if kind == "call":
            return (S * math.exp(-q * T) * ncdf(d1)
                    - K * math.exp(-r * T) * ncdf(d2))
        return (K * math.exp(-r * T) * ncdf(-d2)
                - S * math.exp(-q * T) * ncdf(-d1))

    def invert(price, S, K, T, r, q, kind):
        lo, hi = 1e-9, 5.0
        if bs_price(S, K, T, r, hi, q, kind) < price:
            raise EvalError(
                "impliedvol: قیمت از سقف نوسان ۵ هم بیشتر است؛ "
                "ورودی‌ها را وارسی کنید")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if bs_price(S, K, T, r, mid, q, kind) < price:
                lo = mid
            else:
                hi = mid
        sigma = 0.5 * (lo + hi)
        for _ in range(50):
            d1 = (math.log(S / K)
                  + (r - q + 0.5 * sigma ** 2) * T) \
                / (sigma * math.sqrt(T))
            vega = (S * math.exp(-q * T)
                    * math.exp(-0.5 * d1 * d1)
                    / math.sqrt(2.0 * math.pi) * math.sqrt(T))
            if vega <= 1e-14:
                break
            step = (bs_price(S, K, T, r, sigma, q, kind)
                    - price) / vega
            sigma -= step
            if abs(step) < 1e-14:
                break
        return sigma

    def impliedvol(it, a):
        if not 5 <= len(a) <= 7:
            raise EvalError(
                "impliedvol پنج تا هفت ورودی می‌خواهد: [vols, info] "
                "= impliedvol(prices, S, strikes, T, r, 'call', q)")
        prices = vector(a[0], "prices قیمت‌های اختیار")
        S = scalar(a[1], "S قیمت دارایی پایه")
        strikes = vector(a[2], "strikes قیمت‌های اعمال")
        T = scalar(a[3], "T زمان تا سررسید (سال)")
        r = scalar(a[4], "r نرخ بدون ریسک")
        kind, q = "call", 0.0
        for v in a[5:]:
            t = H["text_of"](v)
            if t is not None:
                if t.strip().lower() not in ("call", "put"):
                    raise EvalError(
                        "impliedvol: نوع اختیار 'call' یا 'put' است")
                kind = t.strip().lower()
            else:
                q = scalar(v, "q بازده سود")
        if prices.shape != strikes.shape:
            raise EvalError(
                "impliedvol: prices و strikes هم‌طول‌اند")
        if S <= 0 or np.any(strikes <= 0):
            raise EvalError("impliedvol: S و strikes مثبت‌اند")
        if T <= 0:
            raise EvalError("impliedvol: T مثبت است (سال)")
        if np.any(prices < 0):
            raise EvalError("impliedvol: prices نامنفی‌اند")
        vols = []
        for price, K in zip(prices, strikes):
            intrinsic = bs_price(S, K, T, r, 0.0, q, kind)
            cap = (S * math.exp(-q * T) if kind == "call"
                   else K * math.exp(-r * T))
            if price < intrinsic - 1e-12 or price > cap + 1e-12:
                raise EvalError(
                    f"impliedvol: قیمت {price:g} برای اعمال "
                    f"{K:g} بیرون کران‌های بدون‌آربیتراژ "
                    f"[{intrinsic:g}, {cap:g}] است")
            if price <= intrinsic + 1e-14:
                vols.append(0.0)
            else:
                vols.append(invert(float(price), S, float(K), T,
                                   r, q, kind))
        vols = np.array(vols)
        forward = S * math.exp((r - q) * T)
        moneyness = np.log(strikes / forward)
        degree = min(2, len(strikes) - 1)
        if degree >= 1:
            coef = np.polyfit(moneyness, vols, degree)
            fitted = np.polyval(coef, moneyness)
            atm = float(np.polyval(coef, 0.0))
        else:
            coef = np.array([vols[0]])
            fitted = vols.copy()
            atm = float(vols[0])
        fields = ["forward", "logMoneyness", "smileCoef",
                  "smileFitted", "smileResiduals", "atmVol", "kind"]
        row = {
            "forward": num(forward),
            "logMoneyness": moneyness.reshape(1, -1),
            "smileCoef": np.asarray(coef).reshape(1, -1),
            "smileFitted": fitted.reshape(1, -1),
            "smileResiduals": (vols - fitted).reshape(1, -1),
            "atmVol": num(atm), "kind": kind,
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [vols.reshape(1, -1), info])

    return {
        "impliedvol": (
            impliedvol,
            "[vols, info] = impliedvol(prices, S, strikes, T, r, "
            "'call', q)\n"
            "نوسان ضمنی بلک–شولز برای بردار قیمت اعمال در یک "
            "سررسید: هر قیمت نخست با کران‌های بدون‌آربیتراژ سنجیده "
            "می‌شود، سپس با دوبخشی کران‌دار و پرداخت نیوتن وارونه "
            "می‌گردد. info قیمت آتی F، لگاریتم پول‌بودن log(K/F)، "
            "برازش درجه‌دو لبخند نوسان بر حسب آن (با کمتر از سه "
            "اعمال، درجه پایین‌تر)، باقیمانده‌های برازش و نوسان "
            "در-پول atmVol از همان برازش را می‌دهد. q پیش‌فرض صفر "
            "است.\n"
            "مثال: [vols, info] = impliedvol([18.140762950606238 "
            "10.450583572185565 6.8330484199715045], 100, "
            "[90 100 110], 1, 0.05)",
            (-1, 2), "مالی و اقتصادسنجی"),
    }
