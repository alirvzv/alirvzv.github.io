"""Phase 321: delay-time inspection optimisation (Christer).

inspopt (phase 226) assumes failures are undetected until the
next inspection; the delay-time model is richer: a defect first
arises (Poisson, rate lambda), then survives a random delay time
H ~ Exp(mean d) before it becomes a failure.  Perfect inspections
every T remove every defect present, so each cycle starts clean.
A defect arising at time t in a cycle fails before the inspection
iff H < T - t, hence per cycle

  E[failures] = lambda [ T - d (1 - exp(-T/d)) ],
  E[found]    = lambda d (1 - exp(-T/d)),

and with inspection cost ci, repair-at-inspection cost cr and
failure cost cf > cr the long-run cost rate is

  g(T) = ci/T + lambda cf [1 - (d/T)(1-exp(-T/d))]
              + lambda cr (d/T)(1-exp(-T/d)).

g(T) -> lambda cf as T -> Inf (never inspect) and -> Inf as
T -> 0; the optimum is found numerically and T = Inf is returned
when inspection never pays.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def positive(name, v, allow_zero=False):
        x = H["scalar"](v)
        if isinstance(x, complex) or not np.isfinite(x) or x < 0 \
                or (x == 0 and not allow_zero):
            raise EvalError(
                f"delayinspect: {name} باید عدد "
                f"{'نامنفی' if allow_zero else 'مثبت'} باشد")
        return float(x)

    def delayinspect(it, a):
        if len(a) != 5:
            raise EvalError(
                "delayinspect پنج ورودی می‌خواهد: [T, cost, info] = "
                "delayinspect(lambda, meanDelay, ci, cr, cf)")
        lam = positive("lambda", a[0])
        d = positive("meanDelay", a[1])
        ci = positive("ci", a[2], allow_zero=True)
        cr = positive("cr", a[3], allow_zero=True)
        cf = positive("cf", a[4])
        if cf <= cr:
            raise EvalError(
                "delayinspect: cf هزینهٔ خرابی باید از cr هزینهٔ "
                "تعمیر هنگام بازرسی بیشتر باشد، وگرنه بازرسی "
                "هیچ‌گاه نمی‌ارزد")

        def g(T):
            frac_found = (d / T) * (1 - np.exp(-T / d))
            return (ci / T + lam * cf * (1 - frac_found)
                    + lam * cr * frac_found)

        if ci == 0:
            # Free inspection: inspect continuously, no failure
            # ever matures; cost rate -> lambda*cr.
            T, cost = 0.0, lam * cr
        else:
            from scipy.optimize import minimize_scalar
            # Search log T over a wide bracket around the delay
            # scale, then compare with the never-inspect limit.
            r = minimize_scalar(
                lambda u: g(np.exp(u)),
                bounds=(np.log(d) - 12, np.log(d) + 12),
                method="bounded", options={"xatol": 1e-12})
            T, cost = float(np.exp(r.x)), float(r.fun)
            if cost >= lam * cf - 1e-12:
                T, cost = float("inf"), lam * cf
        if np.isinf(T):
            fail_frac, found_frac = 1.0, 0.0
        elif T == 0:
            fail_frac, found_frac = 0.0, 1.0
        else:
            found_frac = (d / T) * (1 - np.exp(-T / d))
            fail_frac = 1 - found_frac
        info = H["StructArray"](
            ["failFraction", "foundFraction", "neverInspectCost",
             "failRate", "inspectRate"],
            [[{"failFraction": np.array([[float(fail_frac)]]),
               "foundFraction": np.array([[float(found_frac)]]),
               "neverInspectCost": np.array([[lam * cf]]),
               "failRate": np.array([[lam * float(fail_frac)]]),
               "inspectRate": np.array(
                   [[0.0 if np.isinf(T) else
                     (float("inf") if T == 0 else 1.0 / T)]])}]])
        return H["multi_out"](
            it, [np.array([[T]]), np.array([[cost]]), info])

    help_text = (
        "[T, cost, info] = delayinspect(lambda, meanDelay, ci, cr, "
        "cf)\n"
        "بازرسی بهینه با مدل زمان تأخیر کریستر: عیب با نرخ "
        "پواسونی lambda پدید می‌آید و پس از زمان تأخیر تصادفی با "
        "میانگین meanDelay (توزیع نمایی) به خرابی می‌رسد؛ بازرسی "
        "کامل هر T واحد زمان همهٔ عیب‌های موجود را برمی‌دارد، پس "
        "هر چرخه پاک آغاز می‌شود. ci هزینهٔ هر بازرسی، cr هزینهٔ "
        "تعمیر عیب یافت‌شده در بازرسی و cf هزینهٔ خرابی است و cf "
        "باید از cr بیشتر باشد. T فاصلهٔ بازرسیِ کمینه‌کنندهٔ نرخ "
        "هزینهٔ بلندمدت و cost همان نرخ کمینه است؛ اگر بازرسی "
        "هیچ‌گاه نیارزد T برابر Inf و cost برابر lambda*cf "
        "می‌شود و با ci صفر، T صفر و cost برابر lambda*cr است. "
        "info.failFraction سهم عیب‌هایی است که پیش از بازرسی "
        "خراب می‌شوند و info.neverInspectCost نرخ هزینهٔ "
        "بی‌بازرسی برای مقایسه است. خروجی تکی همان T است.\n"
        "مثال: [T, cost, info] = delayinspect(0.5, 2, 10, 20, 200)")
    return {"delayinspect": (delayinspect, help_text, (5, 3),
                              "جعبه‌ابزار مهندسی صنایع")}
