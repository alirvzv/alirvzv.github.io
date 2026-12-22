"""Phase 773: greeks -- full Black-Scholes sensitivity set.

First order delta/gamma/vega/theta/rho plus the second-order
vanna (d delta/d sigma), volga (d vega/d sigma), charm
(d delta/d calendar time), speed (d gamma/d S) and color
(d gamma/d calendar time), all closed form with dividend yield q.
Vega and volga are per 1.00 volatility, theta/charm/color per year,
rho per 1.00 rate.  blsdelta/blsgamma/... give the first-order
sensitivities one at a time; greeks returns the whole ladder,
including the cross and third-order terms, in one struct.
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
            raise EvalError(f"greeks: {name} اسکالر عددی است") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"greeks: {name} متناهی است")
        return x

    def ncdf(x):
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    def npdf(x):
        return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

    def greeks(it, a):
        if not 5 <= len(a) <= 7:
            raise EvalError(
                "greeks پنج تا هفت ورودی می‌خواهد: g = greeks(S, K, "
                "T, r, sigma, q, 'call')")
        S = scalar(a[0], "S قیمت دارایی پایه")
        K = scalar(a[1], "K قیمت اعمال")
        T = scalar(a[2], "T زمان تا سررسید (سال)")
        r = scalar(a[3], "r نرخ بدون ریسک")
        sigma = scalar(a[4], "sigma نوسان")
        q, kind = 0.0, "call"
        for v in a[5:]:
            t = H["text_of"](v)
            if t is not None:
                if t.strip().lower() not in ("call", "put"):
                    raise EvalError(
                        "greeks: نوع اختیار 'call' یا 'put' است")
                kind = t.strip().lower()
            else:
                q = scalar(v, "q بازده سود")
        if S <= 0 or K <= 0:
            raise EvalError("greeks: S و K مثبت‌اند")
        if T <= 0:
            raise EvalError("greeks: T مثبت است (سال)")
        if sigma <= 0:
            raise EvalError("greeks: sigma مثبت است")
        sqrt_t = math.sqrt(T)
        vol_sqrt = sigma * sqrt_t
        d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) \
            / vol_sqrt
        d2 = d1 - vol_sqrt
        disc_q = math.exp(-q * T)
        disc_r = math.exp(-r * T)
        pdf = npdf(d1)
        gamma = disc_q * pdf / (S * vol_sqrt)
        vega = S * disc_q * pdf * sqrt_t
        vanna = -disc_q * pdf * d2 / sigma
        volga = vega * d1 * d2 / sigma
        speed = -gamma / S * (d1 / vol_sqrt + 1.0)
        charm_kernel = disc_q * pdf * (
            2.0 * (r - q) * T - d2 * vol_sqrt) / (2.0 * T * vol_sqrt)
        # Calendar-time derivative: minus d(gamma)/dT.
        color = disc_q * pdf / (2.0 * S * T * vol_sqrt) * (
            2.0 * q * T + 1.0
            + (2.0 * (r - q) * T - d2 * vol_sqrt) * d1 / vol_sqrt)
        if kind == "call":
            price = S * disc_q * ncdf(d1) - K * disc_r * ncdf(d2)
            delta = disc_q * ncdf(d1)
            theta = (-S * disc_q * pdf * sigma / (2.0 * sqrt_t)
                     - r * K * disc_r * ncdf(d2)
                     + q * S * disc_q * ncdf(d1))
            rho = K * T * disc_r * ncdf(d2)
            charm = q * disc_q * ncdf(d1) - charm_kernel
        else:
            price = K * disc_r * ncdf(-d2) - S * disc_q * ncdf(-d1)
            delta = -disc_q * ncdf(-d1)
            theta = (-S * disc_q * pdf * sigma / (2.0 * sqrt_t)
                     + r * K * disc_r * ncdf(-d2)
                     - q * S * disc_q * ncdf(-d1))
            rho = -K * T * disc_r * ncdf(-d2)
            charm = -q * disc_q * ncdf(-d1) - charm_kernel
        fields = ["price", "delta", "gamma", "vega", "theta", "rho",
                  "vanna", "volga", "charm", "speed", "color",
                  "d1", "d2", "kind"]
        row = {
            "price": num(price), "delta": num(delta),
            "gamma": num(gamma), "vega": num(vega),
            "theta": num(theta), "rho": num(rho),
            "vanna": num(vanna), "volga": num(volga),
            "charm": num(charm), "speed": num(speed),
            "color": num(color), "d1": num(d1), "d2": num(d2),
            "kind": kind,
        }
        return multi_out(it, [StructArray(fields, [[row]])])

    return {
        "greeks": (
            greeks,
            "g = greeks(S, K, T, r, sigma, q, 'call')\n"
            "همهٔ حساسیت‌های بلک–شولز در یک ساختار: مرتبهٔ اول "
            "delta و gamma و vega و theta و rho، به‌علاوهٔ مرتبهٔ "
            "دوم vanna (مشتق دلتا نسبت به نوسان)، volga (مشتق وگا "
            "نسبت به نوسان)، charm (مشتق دلتا نسبت به گذر زمان "
            "تقویمی)، speed (مشتق گاما نسبت به قیمت پایه) و color "
            "(مشتق گاما نسبت به گذر زمان). q بازده سود پیوسته و "
            "پیش‌فرضش صفر است؛ vega و volga به ازای ۱٫۰۰ نوسان، "
            "theta و charm و color سالانه و rho به ازای ۱٫۰۰ نرخ "
            "است. قیمت و d1 و d2 هم در ساختار هست.\n"
            "مثال: g = greeks(100, 100, 1, 0.05, 0.2, 0, 'call')",
            (-1, 1), "مالی و اقتصادسنجی"),
    }
