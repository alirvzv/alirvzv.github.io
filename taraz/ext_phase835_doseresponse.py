"""Phase 835: doseresponse -- four-parameter Hill/Emax fit.

y = bottom + (top-bottom) / (1 + (EC50/x)^hill), fitted by
bounded least squares over [bottom, top, log EC50, hill]; the
canonicalised to hill>0 with bottom/top the low-/high-dose asymptotes.
ECp for a fraction p of the span is EC50*(p/(1-p))^(1/hill).
"""
import math

from scipy.optimize import least_squares


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, name):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"doseresponse: {name} بردار عددی "
                            "است") from None
        if arr.size == 0 or min(arr.shape) != 1 \
                or not np.all(np.isfinite(arr)):
            raise EvalError(f"doseresponse: {name} بردار ناتهی "
                            "متناهی است")
        return arr.ravel()

    def model(params, x):
        bottom, top, log_ec50, hill = params
        ec50 = math.exp(log_ec50)
        out = np.empty_like(x, dtype=float)
        pos = x > 0
        out[pos] = bottom + (top - bottom) / (
            1 + (ec50 / x[pos]) ** hill)
        out[~pos] = bottom if hill > 0 else top
        return out

    def doseresponse(it, a):
        if len(a) != 2:
            raise EvalError("doseresponse دو ورودی می‌خواهد: "
                            "[params, info] = doseresponse(dose, "
                            "response)")
        dose = vec(a[0], "dose")
        resp = vec(a[1], "response")
        if len(dose) != len(resp):
            raise EvalError("doseresponse: dose و response هم‌طول "
                            "اند")
        if len(dose) < 5:
            raise EvalError("doseresponse: دست‌کم 5 نقطه برای "
                            "برازش چهارپارامتری لازم است")
        if np.any(dose < 0):
            raise EvalError("doseresponse: dose نامنفی است")
        positive = dose[dose > 0]
        if len(np.unique(positive)) < 4:
            raise EvalError("doseresponse: دست‌کم 4 دوز مثبت "
                            "متمایز لازم است")
        if np.ptp(resp) == 0:
            raise EvalError("doseresponse: response ثابت است و "
                            "منحنی تعریف نمی‌شود")
        corr = np.corrcoef(np.log(np.maximum(dose, positive.min())),
                           resp)[0, 1]
        hill0 = 1.0 if corr >= 0 else -1.0
        span = float(np.ptp(resp))
        lo = [resp.min() - span, resp.min() - span,
              math.log(positive.min()) - 5, -10.0]
        hi = [resp.max() + span, resp.max() + span,
              math.log(positive.max()) + 5, 10.0]
        best = None
        for bottom0, top0 in ((resp.min(), resp.max()),
                              (resp.max(), resp.min())):
            x0 = [bottom0, top0,
                  math.log(float(np.median(positive))), hill0]
            x0 = [min(max(v, lo[i] + 1e-9), hi[i] - 1e-9)
                  for i, v in enumerate(x0)]
            sol = least_squares(
                lambda p: model(p, dose) - resp, x0,
                bounds=(lo, hi), max_nfev=2000)
            if best is None or sol.cost < best.cost:
                best = sol
        bottom, top, log_ec50, hill = best.x
        if hill < 0:
            # Canonical form: hill > 0, bottom is the low-dose
            # asymptote and top the high-dose one (top < bottom
            # then means inhibition).  Swapping the asymptotes
            # and negating hill leaves the curve unchanged.
            bottom, top, hill = top, bottom, -hill
        if abs(hill) < 1e-6:
            raise EvalError("doseresponse: شیب هیل صفر شد؛ پاسخ "
                            "به دوز وابسته نیست")
        ec50 = math.exp(log_ec50)
        predicted = model(best.x, dose)
        residuals = resp - predicted
        ss_res = float(np.sum(residuals ** 2))
        ss_tot = float(np.sum((resp - resp.mean()) ** 2))
        r2 = 1 - ss_res / ss_tot

        def ecp(p):
            return ec50 * (p / (1 - p)) ** (1 / hill)

        fields = ["predicted", "residuals", "rSquared", "rmse",
                  "ec10", "ec50", "ec90", "span"]
        row = {
            "predicted": np.array([predicted]),
            "residuals": np.array([residuals]),
            "rSquared": num(r2),
            "rmse": num(math.sqrt(ss_res / len(resp))),
            "ec10": num(ecp(0.1)),
            "ec50": num(ec50),
            "ec90": num(ecp(0.9)),
            "span": num(top - bottom),
        }
        info = StructArray(fields, [[row]])
        params = np.array([[bottom, top, ec50, hill]])
        return multi_out(it, [params, info])

    return {
        "doseresponse": (
            doseresponse,
            "[params, info] = doseresponse(dose, response)\n"
            "برازش منحنی چهارپارامتری هیل/Emax: پاسخ برابر "
            "bottom+(top-bottom)/(1+(EC50/dose)^hill) با کمترین "
            "مربعات مقید؛ params بردار [bottom top EC50 hill] "
            "است که bottom مجانب دوز پایین، top مجانب دوز بالا "
            "(top<bottom یعنی مهار) و hill شیب مثبت هیل است. "
            "info پیش‌بینی و باقیمانده‌ها، R2، RMSE و دوزهای "
            "EC10 و EC50 و EC90 (دوز رسیدن به ۱۰ و ۵۰ و ۹۰ درصد "
            "دامنهٔ پاسخ) را می‌دهد.\n"
            "مثال: [params, info] = doseresponse([0.1 0.3 1 3 10 "
            "30 100 300], [6 8 14 28 55 82 97 104])",
            (-1, 2), "سلامت و اپیدمیولوژی"),
    }
