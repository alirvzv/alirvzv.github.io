"""Phase 289: kaplanmeier - Kaplan-Meier survival estimator.

Requested topic, name free in mr.BUILTINS.  Beyond the step curve this
returns Greenwood log-log confidence limits, the median survival with
a Brookmeyer-Crowley interval (where the confidence band crosses
0.5), numbers at risk, and the restricted mean survival time (RMST)
to Tau with its Greenwood-based standard error.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    scalar = H["scalar"]
    StructArray = H["StructArray"]

    def err(msg):
        raise EvalError(msg)

    def num(x):
        return np.array([[float(x)]])

    def vec(v, what):
        if text_of(v) is not None:
            err(f"kaplanmeier: {what} بردار عددی است، نه رشته")
        a = as_array(v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.size == 0 or min(a.shape) != 1:
            err(f"kaplanmeier: {what} بردار ناتهی است")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err(f"kaplanmeier: {what} باید حقیقی باشد")
            a = a.real
        a = a.ravel().astype(float)
        if not np.all(np.isfinite(a)):
            err(f"kaplanmeier: {what} باید متناهی باشد")
        return a

    def kaplanmeier(it, a):
        if len(a) < 2:
            err("kaplanmeier دو ورودی می‌خواهد: [t, S, lo, hi, "
                "stats] = kaplanmeier(times, event)")
        times = vec(a[0], "زمان‌ها")
        event = vec(a[1], "نشانگر رویداد")
        if len(times) != len(event):
            err("kaplanmeier: زمان و نشانگر رویداد هم‌طول‌اند")
        if np.any(times < 0):
            err("kaplanmeier: زمان‌ها نامنفی‌اند")
        if np.any((event != 0) & (event != 1)):
            err("kaplanmeier: نشانگر رویداد 1 (رویداد) یا 0 "
                "(سانسورشده) است")
        if not np.any(event == 1):
            err("kaplanmeier: دست‌کم یک رویداد لازم است")
        opts = name_value("kaplanmeier", list(a[2:]),
                          ["Alpha", "Tau"])
        alpha = 0.05
        if "Alpha" in opts:
            try:
                alpha = float(scalar(opts["Alpha"]))
            except EvalError:
                err("kaplanmeier: Alpha عددی میان 0 و 1 است")
            if not 0 < alpha < 1:
                err("kaplanmeier: Alpha میان 0 و 1 است")
        tau = float(times.max())
        if "Tau" in opts:
            try:
                tau = float(scalar(opts["Tau"]))
            except EvalError:
                err("kaplanmeier: Tau عدد مثبت است")
            if not np.isfinite(tau) or tau <= 0:
                err("kaplanmeier: Tau باید مثبت باشد")
            if tau > times.max():
                err("kaplanmeier: Tau از بزرگ‌ترین زمان مشاهده "
                    "بیشتر نمی‌شود (برون‌یابی نمی‌کنیم)")
        from scipy.special import ndtri
        z = float(ndtri(1 - alpha / 2))

        event_times = np.sort(np.unique(times[event == 1]))
        ts, surv, lo, hi = [0.0], [1.0], [1.0], [1.0]
        n_risk, n_event, n_cens = [float(len(times))], [0.0], [0.0]
        s, greenwood = 1.0, 0.0
        # For RMST variance: A_i = integral of S from t_i to tau,
        # filled after the curve is known; keep per-event terms.
        gw_terms = []
        for t in event_times:
            r = float(np.sum(times >= t))
            d = float(np.sum((times == t) & (event == 1)))
            c = float(np.sum((times == t) & (event == 0)))
            if r > d:
                greenwood += d / (r * (r - d))
                gw_terms.append((float(t), d / (r * (r - d))))
            else:
                gw_terms.append((float(t), 0.0))
            s *= 1.0 - d / r
            ts.append(float(t))
            surv.append(float(s))
            n_risk.append(r)
            n_event.append(d)
            n_cens.append(c)
            if s <= 0 or s >= 1:
                lo.append(float(s))
                hi.append(float(s))
            else:
                # log-log transform: se of log(-log S).
                se_ll = math.sqrt(greenwood) / abs(math.log(s))
                theta = math.log(-math.log(s))
                lo.append(math.exp(-math.exp(theta + z * se_ll)))
                hi.append(math.exp(-math.exp(theta - z * se_ll)))
        ts_a = np.array(ts)
        surv_a = np.array(surv)
        lo_a, hi_a = np.array(lo), np.array(hi)

        def first_cross(band):
            hit = np.flatnonzero(band <= 0.5)
            return float(ts_a[hit[0]]) if len(hit) else float("nan")

        median = first_cross(surv_a)
        # Brookmeyer-Crowley: times where the band contains 0.5.
        med_lo = first_cross(lo_a)
        med_hi = first_cross(hi_a)

        # RMST: integral of the step function to tau; S is constant
        # on [t_i, t_{i+1}) at surv[i] (value after events at t_i,
        # with surv[0] = 1 on [0, t_1)).
        edges = np.minimum(ts_a, tau)
        widths = np.diff(np.append(edges, tau))
        widths = np.maximum(widths, 0.0)
        # segment i starts at ts[i]; only segments starting < tau.
        seg = ts_a < tau
        rmst = float(np.sum(surv_a[seg] * widths[seg]))
        # Var(RMST) = sum_i A_i^2 * d_i/(r_i(r_i-d_i)),
        # A_i = integral_{t_i}^{tau} S(u) du.
        rmst_var = 0.0
        for t_i, term in gw_terms:
            if t_i >= tau or term == 0.0:
                continue
            j = int(np.flatnonzero(ts_a == t_i)[0])
            a_i = float(np.sum(surv_a[j:][ts_a[j:] < tau]
                               * widths[j:][ts_a[j:] < tau]))
            rmst_var += a_i ** 2 * term
        rmst_se = math.sqrt(rmst_var)
        stats = StructArray(
            ["median", "medianCI", "rmst", "rmstSE", "rmstCI",
             "tau", "n", "events", "censored", "nRisk", "nEvent",
             "nCensored", "alpha"],
            [[{
                "median": num(median),
                "medianCI": np.array([[med_lo, med_hi]]),
                "rmst": num(rmst),
                "rmstSE": num(rmst_se),
                "rmstCI": np.array([[rmst - z * rmst_se,
                                     rmst + z * rmst_se]]),
                "tau": num(tau),
                "n": num(len(times)),
                "events": num(np.sum(event == 1)),
                "censored": num(np.sum(event == 0)),
                "nRisk": np.array(n_risk).reshape(-1, 1),
                "nEvent": np.array(n_event).reshape(-1, 1),
                "nCensored": np.array(n_cens).reshape(-1, 1),
                "alpha": num(alpha),
            }]])
        return multi_out(it, [ts_a.reshape(-1, 1),
                              surv_a.reshape(-1, 1),
                              lo_a.reshape(-1, 1),
                              hi_a.reshape(-1, 1), stats])

    return {"kaplanmeier": (
        kaplanmeier,
        "[t, S, lo, hi, stats] = kaplanmeier(times, event, 'Alpha', "
        "0.05, 'Tau', tau)\n"
        "برآورد کاپلان-مایر تابع بقا با سانسور راست: t زمان‌های "
        "رویداد (با 0 در آغاز)، S بقای پس از هر زمان، و lo و hi "
        "کران‌های اطمینان گرین‌وود با تبدیل log-log است. stats "
        "دارای median با فاصلهٔ بروکمیر-کراولی، rmst (میانگین بقای "
        "محدود تا Tau، پیش‌فرض بزرگ‌ترین زمان) با خطای استاندارد، "
        "و nRisk و nEvent در هر زمان است.\n"
        "مثال: [t, S, lo, hi, stats] = kaplanmeier([1; 2; 3; 4; 5], "
        "[1; 1; 0; 1; 1])",
        (-1, 5), "آمار و احتمال")}
