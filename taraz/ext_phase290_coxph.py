"""Phase 290: coxph - Cox proportional hazards regression.

Replacement topic: the requested name 'logrank' already exists in
mr.BUILTINS (phase 216).  Partial likelihood with Breslow tie
handling, Newton-Raphson with step-halving, standard errors from the
observed information, Breslow baseline cumulative hazard, hazard
ratios with confidence limits, and Harrell's concordance.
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

    def real_mat(v, what):
        if text_of(v) is not None:
            err(f"coxph: {what} عددی است، نه رشته")
        a = as_array(v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            err(f"coxph: {what} ماتریس دوبعدی ناتهی است")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err(f"coxph: {what} باید حقیقی باشد")
            a = a.real
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            err(f"coxph: {what} باید متناهی باشد (NaN و Inf نه)")
        return a

    def coxph(it, a):
        if len(a) < 3:
            err("coxph سه ورودی می‌خواهد: [b, loglik, stats] = "
                "coxph(X, times, event)")
        X = real_mat(a[0], "X")
        tv = real_mat(a[1], "times")
        ev = real_mat(a[2], "event")
        if min(tv.shape) != 1 or min(ev.shape) != 1:
            err("coxph: times و event بردارند")
        times, event = tv.ravel(), ev.ravel()
        n, p = X.shape
        if len(times) != n or len(event) != n:
            err("coxph: شمار سطرهای X و طول times و event یکی است")
        if np.any(times < 0):
            err("coxph: زمان‌ها نامنفی‌اند")
        if np.any((event != 0) & (event != 1)):
            err("coxph: نشانگر رویداد 1 یا 0 است")
        if np.sum(event) < p + 1:
            err("coxph: رویدادها برای برآورد ضرایب کافی نیستند")
        if np.any(X.std(axis=0) == 0):
            err("coxph: ستون ثابت در X شناسایی‌پذیر نیست "
                "(مدل کاکس عرض از مبدأ ندارد)")
        opts = name_value("coxph", list(a[3:]),
                          ["Alpha", "MaxIter"])
        alpha, max_iter = 0.05, 100
        if "Alpha" in opts:
            try:
                alpha = float(scalar(opts["Alpha"]))
            except EvalError:
                err("coxph: Alpha عددی میان 0 و 1 است")
            if not 0 < alpha < 1:
                err("coxph: Alpha میان 0 و 1 است")
        if "MaxIter" in opts:
            try:
                mv = float(scalar(opts["MaxIter"]))
            except EvalError:
                err("coxph: MaxIter عدد صحیح مثبت است")
            if mv != int(mv) or mv < 1:
                err("coxph: MaxIter عدد صحیح مثبت است")
            max_iter = int(mv)
        from scipy.special import ndtri
        zcrit = float(ndtri(1 - alpha / 2))

        event_times = np.sort(np.unique(times[event == 1]))
        # Precompute risk sets and event sets per distinct event time.
        groups = []
        for t in event_times:
            risk = np.flatnonzero(times >= t)
            died = np.flatnonzero((times == t) & (event == 1))
            groups.append((t, risk, died))

        def loglik_grad_info(b):
            xb = X @ b
            exb = np.exp(xb - xb.max())
            ll = 0.0
            grad = np.zeros(p)
            info = np.zeros((p, p))
            for t, risk, died in groups:
                d = len(died)
                w = exb[risk]
                sw = w.sum()
                xbar = (X[risk] * w[:, None]).sum(axis=0) / sw
                ll += xb[died].sum() - d * (math.log(sw) + xb.max())
                grad += X[died].sum(axis=0) - d * xbar
                Xc = X[risk] - xbar
                info += d * ((Xc * w[:, None]).T @ Xc) / sw
            return ll, grad, info

        b = np.zeros(p)
        ll, grad, info = loglik_grad_info(b)
        ll_null = ll
        converged = False
        iters = 0
        for iters in range(1, max_iter + 1):
            if np.max(np.abs(grad)) < 1e-9 * max(1.0, np.sum(event)):
                converged = True
                break
            try:
                step = np.linalg.solve(info, grad)
            except np.linalg.LinAlgError:
                err("coxph: ماتریس اطلاعات تکین است؛ ستون‌های X "
                    "هم‌خط‌اند")
            t = 1.0
            while t > 1e-12:
                bn = b + t * step
                lln, gradn, infon = loglik_grad_info(bn)
                if lln >= ll - 1e-12:
                    break
                t /= 2.0
            else:
                err("coxph: گام نیوتن پیشرفت نمی‌کند")
            b, ll, grad, info = bn, lln, gradn, infon
            if np.max(np.abs(b)) > 50:
                err("coxph: ضرایب واگرا شدند؛ جدایی کامل رخ داده "
                    "است")
        if not converged and np.max(np.abs(grad)) >= 1e-6:
            err("coxph: در MaxIter همگرا نشد؛ MaxIter را بیشتر کنید")
        try:
            cov = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            err("coxph: ماتریس اطلاعات تکین است")
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
        z = b / se
        pval = np.array([math.erfc(abs(v) / math.sqrt(2.0))
                         for v in z])
        hr = np.exp(np.clip(b, -700, 700))
        hr_lo = np.exp(np.clip(b - zcrit * se, -700, 700))
        hr_hi = np.exp(np.clip(b + zcrit * se, -700, 700))
        # Breslow baseline cumulative hazard.
        xb = X @ b
        exb = np.exp(xb)
        H0 = np.zeros(len(groups))
        cum = 0.0
        for i, (t, risk, died) in enumerate(groups):
            cum += len(died) / exb[risk].sum()
            H0[i] = cum
        # Harrell's concordance over comparable pairs.
        conc = disc = ties = 0.0
        order = np.argsort(times)
        ts_s, ev_s, xb_s = times[order], event[order], xb[order]
        for i in range(n):
            if ev_s[i] != 1:
                continue
            later = ts_s > ts_s[i]
            if not np.any(later):
                continue
            diff = xb_s[i] - xb_s[later]
            conc += np.sum(diff > 0)
            disc += np.sum(diff < 0)
            ties += np.sum(diff == 0)
        pairs = conc + disc + ties
        concordance = (conc + 0.5 * ties) / pairs if pairs else \
            float("nan")
        lr = 2.0 * (ll - ll_null)
        from scipy.special import gammaincc
        lr_p = float(gammaincc(p / 2.0, lr / 2.0)) if lr > 0 else 1.0
        stats = StructArray(
            ["se", "z", "p", "hr", "hrCI", "baselineTimes",
             "baselineCumHaz", "concordance", "loglikNull",
             "lrStat", "lrP", "n", "events", "iterations"],
            [[{
                "se": se.reshape(-1, 1), "z": z.reshape(-1, 1),
                "p": pval.reshape(-1, 1), "hr": hr.reshape(-1, 1),
                "hrCI": np.c_[hr_lo, hr_hi],
                "baselineTimes": event_times.reshape(-1, 1),
                "baselineCumHaz": H0.reshape(-1, 1),
                "concordance": num(concordance),
                "loglikNull": num(ll_null),
                "lrStat": num(lr), "lrP": num(lr_p),
                "n": num(n), "events": num(np.sum(event)),
                "iterations": num(iters),
            }]])
        return multi_out(it, [b.reshape(-1, 1), num(ll), stats])

    return {"coxph": (
        coxph,
        "[b, loglik, stats] = coxph(X, times, event)\n"
        "رگرسیون مخاطرات متناسب کاکس با درست‌نمایی جزئی و رسیدگی "
        "برسلو به تساوی زمان‌ها: b ضرایب لگ‌نسبت مخاطره (بدون عرض "
        "از مبدأ؛ ستون ثابت نگذارید) و loglik درست‌نمایی جزئی است. "
        "stats دارای se و z و p و hr با فاصلهٔ اطمینان، مخاطرهٔ "
        "تجمعی پایهٔ برسلو، concordance هارل و آزمون نسبت "
        "درست‌نمایی است.\n"
        "مثال: [b, loglik, stats] = coxph([0; 0; 1; 1; 0; 1; 0; 1], "
        "[5; 6; 1; 2; 7; 3; 8; 4], [1; 1; 1; 1; 0; 1; 1; 0])",
        (-1, 3), "آمار و احتمال")}
