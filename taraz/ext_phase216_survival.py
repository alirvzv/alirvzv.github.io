"""Phase 216: kmcurve (Kaplan-Meier) and logrank test."""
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

    def vec(name, v, what):
        if text_of(v) is not None:
            err(f"{name}: {what} بردار عددی است، نه رشته")
        a = as_array(v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.size == 0 or min(a.shape) != 1:
            err(f"{name}: {what} بردار ناتهی است")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err(f"{name}: {what} باید حقیقی باشد")
            a = a.real
        a = a.ravel().astype(float)
        if not np.all(np.isfinite(a)):
            err(f"{name}: {what} باید متناهی باشد (NaN و Inf نه)")
        return a

    def survival_data(name, times, event):
        t = vec(name, times, "زمان‌ها")
        e = vec(name, event, "نشانگر رویداد")
        if len(t) != len(e):
            err(f"{name}: زمان و نشانگر رویداد هم‌طول‌اند")
        if np.any(t < 0):
            err(f"{name}: زمان‌ها نامنفی‌اند")
        if np.any((e != 0) & (e != 1)):
            err(f"{name}: نشانگر رویداد 1 (رویداد) یا 0 "
                "(سانسورشده) است")
        return t, e

    def kmcurve(it, a):
        if len(a) < 2:
            err("kmcurve دو ورودی می‌خواهد: "
                "[t, S, lo, hi, stats] = kmcurve(times, event)")
        times, event = survival_data("kmcurve", a[0], a[1])
        opts = name_value("kmcurve", list(a[2:]), ["Alpha"])
        alpha = 0.05
        if "Alpha" in opts:
            try:
                alpha = float(scalar(opts["Alpha"]))
            except EvalError:
                err("kmcurve: Alpha عددی میان 0 و 1 است")
            if not 0 < alpha < 1:
                err("kmcurve: Alpha میان 0 و 1 است")
        from scipy.special import ndtri
        z = float(ndtri(1 - alpha / 2))
        event_times = np.sort(np.unique(times[event == 1]))
        # Step points: t=0 with S=1, then each distinct event time.
        ts = [0.0]
        surv = [1.0]
        lo = [1.0]
        hi = [1.0]
        s = 1.0
        greenwood = 0.0  # sum d / (r (r-d))
        for t in event_times:
            at_risk = np.sum(times >= t)
            d = np.sum((times == t) & (event == 1))
            if at_risk > d:
                greenwood += d / (at_risk * (at_risk - d))
            s *= 1.0 - d / at_risk
            ts.append(float(t))
            surv.append(float(s))
            if s <= 0:
                lo.append(0.0)
                hi.append(0.0)
            elif s >= 1:
                lo.append(1.0)
                hi.append(1.0)
            else:
                # Log-log transformed Greenwood interval.
                se = math.sqrt(greenwood) / abs(math.log(s))
                lo.append(float(s ** math.exp(z * se)))
                hi.append(float(s ** math.exp(-z * se)))
        ts = np.array(ts)
        surv = np.array(surv)
        below = np.where(surv <= 0.5)[0]
        median = float(ts[below[0]]) if len(below) else float("nan")
        stats = StructArray(
            ["median", "n", "events", "censored", "alpha"],
            [[{
                "median": np.array([[median]]),
                "n": np.array([[float(len(times))]]),
                "events": np.array([[float(np.sum(event))]]),
                "censored": np.array(
                    [[float(len(times) - np.sum(event))]]),
                "alpha": np.array([[alpha]]),
            }]])
        return multi_out(it, [ts.reshape(-1, 1),
                              surv.reshape(-1, 1),
                              np.array(lo).reshape(-1, 1),
                              np.array(hi).reshape(-1, 1), stats])

    def logrank(it, a):
        if len(a) == 3:
            times, event = survival_data("logrank", a[0], a[1])
            group = vec("logrank", a[2], "گروه")
            if len(group) != len(times):
                err("logrank: گروه برای هر مشاهده یک برچسب دارد")
            labels = np.unique(group)
            if len(labels) != 2:
                err("logrank: دقیقاً دو گروه لازم است")
            mask = group == labels[0]
            t1, e1 = times[mask], event[mask]
            t2, e2 = times[~mask], event[~mask]
        elif len(a) == 4:
            t1, e1 = survival_data("logrank", a[0], a[1])
            t2, e2 = survival_data("logrank", a[2], a[3])
        else:
            err("logrank یا (times, event, group) می‌خواهد یا "
                "(t1, e1, t2, e2): [p, chi2, stats] = "
                "logrank(t1, e1, t2, e2)")
        if np.sum(e1) + np.sum(e2) == 0:
            err("logrank: هیچ رویدادی نیست؛ آزمون معنا ندارد")
        event_times = np.sort(np.unique(
            np.concatenate([t1[e1 == 1], t2[e2 == 1]])))
        o1 = e_exp1 = var = 0.0
        o2 = e_exp2 = 0.0
        for t in event_times:
            r1 = np.sum(t1 >= t)
            r2 = np.sum(t2 >= t)
            d1 = np.sum((t1 == t) & (e1 == 1))
            d2 = np.sum((t2 == t) & (e2 == 1))
            r, d = r1 + r2, d1 + d2
            if r == 0 or d == 0:
                continue
            o1 += d1
            o2 += d2
            e_exp1 += d * r1 / r
            e_exp2 += d * r2 / r
            if r > 1:
                var += (r1 * r2 * d * (r - d)) / (r ** 2 * (r - 1))
        if var <= 0:
            err("logrank: واریانس آماره صفر است (گروه‌ها در زمان "
                "رویدادها هم‌پوشانی ندارند)")
        chi2 = (o1 - e_exp1) ** 2 / var
        zstat = (o1 - e_exp1) / math.sqrt(var)
        p = math.erfc(math.sqrt(chi2 / 2))  # chi-square, 1 dof
        stats = StructArray(
            ["observed", "expected", "variance", "z", "chi2", "p",
             "dfe"],
            [[{
                "observed": np.array([[o1], [o2]]),
                "expected": np.array([[e_exp1], [e_exp2]]),
                "variance": np.array([[var]]),
                "z": np.array([[zstat]]),
                "chi2": np.array([[chi2]]),
                "p": np.array([[p]]),
                "dfe": np.array([[1.0]]),
            }]])
        return multi_out(it, [np.array([[p]]),
                              np.array([[chi2]]), stats])

    cat = "آمار و احتمال"
    return {
        "kmcurve": (kmcurve,
                    "[t, S, lo, hi, stats] = kmcurve(times, event)\n"
                    "برآورد کاپلان-مایر تابع بقا: times زمان مشاهده "
                    "و event نشانگر 1 (رویداد) یا 0 (سانسورشده) "
                    "است. t زمان‌های رویداد (با 0 در آغاز)، S بقای "
                    "برآوردی پس از هر زمان، و lo و hi کران‌های "
                    "اطمینان گرین‌وود با تبدیل log-log اند (سطح با "
                    "'Alpha'، پیش‌فرض 0.05). stats دارای median "
                    "(نخستین زمان با S<=0.5، وگرنه NaN) و n و events "
                    "و censored است.\n"
                    "مثال: [t, S, lo, hi, stats] = kmcurve("
                    "[1; 2; 3; 4], [1; 1; 0; 1])",
                    (-1, 5), cat),
        "logrank": (logrank,
                    "[p, chi2, stats] = logrank(t1, e1, t2, e2)  یا  "
                    "logrank(times, event, group)\n"
                    "آزمون لگ‌رتبهٔ برابری دو منحنی بقا: در هر زمان "
                    "رویداد، رویدادهای دیده‌شدهٔ گروه نخست با "
                    "امید ریاضی زیر فرض صفر سنجیده می‌شود؛ chi2 "
                    "آمارهٔ کای‌دو با یک درجهٔ آزادی و p مقدار "
                    "احتمال آن است. stats دارای observed و expected "
                    "هر دو گروه و variance و z است.\n"
                    "مثال: [p, chi2, stats] = logrank([1; 2; 3], "
                    "[1; 1; 1], [4; 5; 6], [1; 1; 1])",
                    (-1, 3), cat),
    }
