"""Phase 470: distillation -- McCabe-Thiele binary distillation.

Theoretical stages for a binary column with constant relative
volatility alpha, feed mole fraction zF of the light component,
feed quality q (q = 1 saturated liquid, q = 0 saturated vapour),
distillate xD, bottoms xB and reflux ratio R, stepped off from the
top (total condenser, stages counted including the reboiler) with
the rectifying and stripping operating lines and the q-line.
Also returns the minimum reflux ratio from the q-line/equilibrium
pinch, the Fenske minimum stage count at total reflux, a Gilliland
(Eduljee) stage estimate as a cross-check, the feed stage, the
stage-by-stage compositions and the product split D/F, B/F.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def scalar(v, what):
        a = H["as_array"](v) if not isinstance(v, str) else None
        if a is None or not isinstance(a, np.ndarray) or a.size != 1 \
                or np.iscomplexobj(a):
            raise EvalError(
                f"distillation: {what} باید اسکالر حقیقی باشد")
        x = float(np.asarray(a, dtype=float).ravel()[0])
        if not math.isfinite(x):
            raise EvalError(f"distillation: {what} باید متناهی باشد")
        return x

    def distillation(it, a):
        if len(a) != 6:
            raise EvalError(
                "distillation شش ورودی می‌خواهد: [N, info] = "
                "distillation(alpha, zF, xD, xB, q, R)")
        alpha = scalar(a[0], "alpha")
        zf = scalar(a[1], "zF")
        xd = scalar(a[2], "xD")
        xb = scalar(a[3], "xB")
        q = scalar(a[4], "q")
        reflux = scalar(a[5], "R")
        if alpha <= 1:
            raise EvalError("distillation: فراریت نسبی alpha باید "
                            "بزرگ‌تر از 1 باشد")
        if not 0 < xb < zf < xd < 1:
            raise EvalError("distillation: باید 0 < xB < zF < xD "
                            "< 1 باشد")
        if reflux <= 0:
            raise EvalError("distillation: نسبت برگشتی R مثبت است")

        def y_eq(x):
            return alpha * x / (1.0 + (alpha - 1.0) * x)

        def x_eq(y):
            return y / (alpha - (alpha - 1.0) * y)

        # Pinch: q-line meets the equilibrium curve.
        if abs(q - 1.0) < 1e-14:
            x_pinch = zf
            y_pinch = y_eq(zf)
        else:
            def g(x):
                y_q = q / (q - 1.0) * x - zf / (q - 1.0)
                return y_eq(x) - y_q
            xs = np.linspace(1e-9, 1 - 1e-9, 20001)
            y_qs = q / (q - 1.0) * xs - zf / (q - 1.0)
            gvals = alpha * xs / (1.0 + (alpha - 1.0) * xs) - y_qs
            x_pinch = None
            for i in range(len(xs) - 1):
                if gvals[i] == 0.0 or gvals[i] * gvals[i + 1] < 0:
                    lo, hi = float(xs[i]), float(xs[i + 1])
                    glo = g(lo)
                    for _ in range(200):
                        mid = 0.5 * (lo + hi)
                        if glo * g(mid) <= 0:
                            hi = mid
                        else:
                            lo, glo = mid, g(mid)
                    cand = 0.5 * (lo + hi)
                    # The relevant pinch lies between xB and xD.
                    if xb < cand < xd:
                        x_pinch = cand
                        break
            if x_pinch is None:
                raise EvalError(
                    "distillation: نقطهٔ پینچ خط q با منحنی تعادل "
                    "میان xB و xD یافت نشد؛ q را وارسی کن")
            y_pinch = y_eq(x_pinch)
        slope_min = (xd - y_pinch) / (xd - x_pinch)
        r_min = slope_min / (1.0 - slope_min) \
            if slope_min < 1 else float("inf")
        if reflux <= r_min:
            raise EvalError(
                f"distillation: R={reflux:g} از نسبت برگشتی "
                f"کمینه Rmin={r_min:.4f} بزرگ‌تر نیست؛ جداسازی با "
                "این برگشتی شدنی نیست")

        # Operating lines and their intersection (feed switch).
        m_rect = reflux / (reflux + 1.0)
        b_rect = xd / (reflux + 1.0)
        if abs(q - 1.0) < 1e-14:
            x_int = zf
        else:
            m_q = q / (q - 1.0)
            b_q = -zf / (q - 1.0)
            x_int = (b_q - b_rect) / (m_rect - m_q)
        y_int = m_rect * x_int + b_rect
        if abs(x_int - xb) < 1e-14:
            raise EvalError("distillation: خط‌های عملیاتی در xB "
                            "به هم می‌رسند؛ ورودی‌ها ناسازگارند")
        m_strip = (y_int - xb) / (x_int - xb)
        b_strip = xb - m_strip * xb

        # Step off stages from the top; y1 = xD (total condenser).
        xs_stage, ys_stage = [], []
        y = xd
        feed_stage = None
        max_stages = 10000
        for stage in range(1, max_stages + 1):
            x = x_eq(y)
            xs_stage.append(x)
            ys_stage.append(y)
            if x <= xb:
                break
            if x > x_int:
                y = m_rect * x + b_rect
            else:
                if feed_stage is None:
                    feed_stage = stage + 1
                y = m_strip * x + b_strip
            if not 0 < y < 1:
                raise EvalError(
                    "distillation: پله‌بندی از بازهٔ ترکیب بیرون "
                    "زد؛ ورودی‌ها را وارسی کن")
        else:
            raise EvalError(
                "distillation: شمار سینی‌ها از 10000 گذشت؛ R به "
                "Rmin نزدیک است")
        n_stages = len(xs_stage)
        if feed_stage is None:
            feed_stage = n_stages
        if n_stages > 1 and xs_stage[-2] > xs_stage[-1]:
            # Interpolate the last stage in log-odds, exact at
            # total reflux where each stage multiplies the odds
            # x/(1-x) by alpha (the Fenske relation).
            def log_odds(x):
                return math.log(x / (1.0 - x))
            frac = (log_odds(xs_stage[-2]) - log_odds(xb)) \
                / (log_odds(xs_stage[-2]) - log_odds(xs_stage[-1]))
            n_frac = (n_stages - 1) + min(1.0, max(0.0, frac))
        else:
            n_frac = float(n_stages)

        n_min = math.log((xd / (1 - xd)) * ((1 - xb) / xb)) \
            / math.log(alpha)
        # Gilliland via the Eduljee correlation.
        x_g = (reflux - r_min) / (reflux + 1.0)
        if 0 < x_g < 1:
            y_g = 1.0 - math.exp(
                ((1 + 54.4 * x_g) / (11 + 117.2 * x_g))
                * ((x_g - 1.0) / math.sqrt(x_g)))
            n_gilliland = (n_min + y_g) / (1.0 - y_g)
        else:
            n_gilliland = float("nan")
        d_frac = (zf - xb) / (xd - xb)
        fields = ["N", "Nfractional", "NminFenske", "Rmin",
                  "Ngilliland", "feedStage", "xStages", "yStages",
                  "distillateFraction", "bottomsFraction",
                  "xPinch", "yPinch"]
        row = {
            "N": num(n_stages),
            "Nfractional": num(n_frac),
            "NminFenske": num(n_min),
            "Rmin": num(r_min),
            "Ngilliland": num(n_gilliland),
            "feedStage": num(feed_stage),
            "xStages": np.array(xs_stage).reshape(-1, 1),
            "yStages": np.array(ys_stage).reshape(-1, 1),
            "distillateFraction": num(d_frac),
            "bottomsFraction": num(1.0 - d_frac),
            "xPinch": num(x_pinch),
            "yPinch": num(y_pinch),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(n_stages), info])

    return {"distillation": (
        distillation,
        "[N, info] = distillation(alpha, zF, xD, xB, q, R)\n"
        "مک‌کیب-تیله برای برج تقطیر دوتایی با فراریت نسبی ثابت "
        "alpha: شمار سینی‌های نظری (با جوش‌آور، بدون چگالندهٔ "
        "کامل) با پله‌بندی از بالای برج روی خط‌های عملیاتی و خط q. "
        "info شمار کسری سینی‌ها، کمینهٔ فنسکه در برگشتی کامل، "
        "نسبت برگشتی کمینه از نقطهٔ پینچ، برآورد گیلیلند، سینی "
        "خوراک، ترکیب هر سینی و سهم محصول بالا و پایین از خوراک "
        "را می‌دهد. q کیفیت خوراک است: 1 مایع اشباع، 0 بخار "
        "اشباع.\n"
        "مثال: [N, info] = distillation(2.45, 0.5, 0.95, 0.05, 1, 2)",
        (6, 2), "جعبه‌ابزار مهندسی صنایع")}
