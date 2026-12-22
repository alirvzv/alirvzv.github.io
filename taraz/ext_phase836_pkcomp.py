"""Phase 836: pk1comp + pk2comp -- compartmental pharmacokinetics.

pk1comp: one compartment, IV bolus (ka=0) or first-order oral
absorption (Bateman function), with optional repeated dosing by
superposition.  AUC_inf per dose = dose/CL, CL = ke*V.

pk2comp: two compartments, IV bolus; biexponential
C = A exp(-alpha t) + B exp(-beta t) with alpha,beta the roots
of s^2-(k10+k12+k21)s+k21*k10.  AUC_inf = dose/(V1*k10),
Vss = V1(1+k12/k21), MRT = Vss/CL.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def sc(v, name, fn):
        try:
            x = float(H["scalar"](v))
        except Exception:
            raise EvalError(f"{fn}: {name} اسکالر عددی است") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"{fn}: {name} متناهی است")
        return x

    def vec(v, name, fn):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"{fn}: {name} بردار عددی است") \
                from None
        if arr.size == 0 or min(arr.shape) != 1 \
                or not np.all(np.isfinite(arr)):
            raise EvalError(f"{fn}: {name} بردار ناتهی متناهی "
                            "است")
        return arr.ravel()

    # --------------------------------------------------- pk1comp
    def pk1comp(it, a):
        if not 5 <= len(a) <= 7:
            raise EvalError("pk1comp پنج تا هفت ورودی می‌خواهد: "
                            "[conc, info] = pk1comp(dose, V, ke, "
                            "ka, times, tau, ndoses)")
        dose = sc(a[0], "dose", "pk1comp")
        vol = sc(a[1], "V", "pk1comp")
        ke = sc(a[2], "ke", "pk1comp")
        ka = sc(a[3], "ka", "pk1comp")
        times = vec(a[4], "times", "pk1comp")
        tau = sc(a[5], "tau", "pk1comp") if len(a) >= 6 else 0.0
        ndoses = sc(a[6], "ndoses", "pk1comp") \
            if len(a) == 7 else 1.0
        if dose <= 0 or vol <= 0 or ke <= 0 or ka < 0:
            raise EvalError("pk1comp: dose و V و ke مثبت و ka "
                            "نامنفی است (ka=0 یعنی تزریق وریدی)")
        if np.any(times < 0):
            raise EvalError("pk1comp: times نامنفی است")
        if ndoses != int(ndoses) or not 1 <= ndoses <= 10000:
            raise EvalError("pk1comp: ndoses عدد صحیح میان 1 و "
                            "10000 است")
        ndoses = int(ndoses)
        if ndoses > 1 and tau <= 0:
            raise EvalError("pk1comp: برای دوز تکرارشونده tau "
                            "فاصلهٔ دوزها مثبت است")

        def single(t):
            # t >= 0 array since one dose
            if ka == 0:
                return dose / vol * np.exp(-ke * t)
            if abs(ka - ke) < 1e-12:
                return dose * ka / vol * t * np.exp(-ke * t)
            return dose * ka / (vol * (ka - ke)) * (
                np.exp(-ke * t) - np.exp(-ka * t))

        conc = np.zeros_like(times)
        for k in range(ndoses):
            dt = times - k * tau
            mask = dt >= 0
            conc[mask] += single(dt[mask])
        peak = int(np.argmax(conc))
        clearance = ke * vol
        fields = ["cmax", "tmax", "aucInf", "halfLife",
                  "clearance", "cssAvg"]
        row = {
            "cmax": num(conc[peak]),
            "tmax": num(times[peak]),
            "aucInf": num(ndoses * dose / clearance),
            "halfLife": num(math.log(2) / ke),
            "clearance": num(clearance),
            "cssAvg": num(dose / (clearance * tau))
            if tau > 0 else num(float("nan")),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [np.array([conc]), info])

    # --------------------------------------------------- pk2comp
    def pk2comp(it, a):
        if len(a) != 6:
            raise EvalError("pk2comp شش ورودی می‌خواهد: "
                            "[conc, info] = pk2comp(dose, V1, k10, "
                            "k12, k21, times)")
        dose = sc(a[0], "dose", "pk2comp")
        v1 = sc(a[1], "V1", "pk2comp")
        k10 = sc(a[2], "k10", "pk2comp")
        k12 = sc(a[3], "k12", "pk2comp")
        k21 = sc(a[4], "k21", "pk2comp")
        times = vec(a[5], "times", "pk2comp")
        if dose <= 0 or v1 <= 0 or k10 <= 0 or k12 < 0 or k21 < 0:
            raise EvalError("pk2comp: dose و V1 و k10 مثبت و k12 "
                            "و k21 نامنفی‌اند")
        if np.any(times < 0):
            raise EvalError("pk2comp: times نامنفی است")
        total = k10 + k12 + k21
        disc = math.sqrt(max(total * total - 4 * k21 * k10, 0.0))
        alpha = (total + disc) / 2
        beta = (total - disc) / 2
        if alpha - beta < 1e-14:
            raise EvalError("pk2comp: ثابت‌های نرخ به ریشهٔ "
                            "تکراری می‌رسند و فرم دو نمایی تعریف "
                            "نمی‌شود")
        coef_a = dose / v1 * (alpha - k21) / (alpha - beta)
        coef_b = dose / v1 * (k21 - beta) / (alpha - beta)
        conc = coef_a * np.exp(-alpha * times) \
            + coef_b * np.exp(-beta * times)
        clearance = v1 * k10
        vss = v1 * (1 + k12 / k21) if k21 > 0 else float("inf")
        fields = ["alpha", "beta", "coefA", "coefB",
                  "halfLifeAlpha", "halfLifeBeta", "aucInf",
                  "clearance", "vss", "mrt"]
        row = {
            "alpha": num(alpha),
            "beta": num(beta),
            "coefA": num(coef_a),
            "coefB": num(coef_b),
            "halfLifeAlpha": num(math.log(2) / alpha),
            "halfLifeBeta": num(math.log(2) / beta)
            if beta > 0 else num(float("inf")),
            "aucInf": num(dose / clearance),
            "clearance": num(clearance),
            "vss": num(vss),
            "mrt": num(vss / clearance),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [np.array([conc]), info])

    return {
        "pk1comp": (
            pk1comp,
            "[conc, info] = pk1comp(dose, V, ke, ka, times, tau, "
            "ndoses)\n"
            "فارماکوکینتیک یک‌محفظه‌ای: ka=0 تزریق وریدی "
            "(dose/V)exp(-ke t) و ka>0 جذب خوراکی مرتبهٔ اول با "
            "تابع بیتمن؛ با tau و ndoses دوزها با برهم‌نهی تکرار "
            "می‌شوند. info بیشینهٔ غلظت و زمانش روی times، "
            "AUC بی‌نهایت کل، نیمه‌عمر ln2/ke، کلیرنس ke*V و "
            "غلظت میانگین حالت پایدار dose/(CL*tau) را می‌دهد.\n"
            "مثال: [conc, info] = pk1comp(100, 10, 0.1, 1, "
            "0:2:24)",
            (-1, 2), "سلامت و اپیدمیولوژی"),
        "pk2comp": (
            pk2comp,
            "[conc, info] = pk2comp(dose, V1, k10, k12, k21, "
            "times)\n"
            "فارماکوکینتیک دومحفظه‌ای با تزریق وریدی: غلظت "
            "دونمایی A exp(-alpha t)+B exp(-beta t) که alpha و "
            "beta ریشه‌های معادلهٔ مشخصهٔ ثابت‌های k10 (حذف)، "
            "k12 و k21 (توزیع) هستند. info هر دو نرخ و نیمه‌عمر، "
            "ضرایب، AUC بی‌نهایت dose/(V1*k10)، کلیرنس، حجم "
            "توزیع حالت پایدار Vss و زمان ماند میانگین MRT را "
            "می‌دهد.\n"
            "مثال: [conc, info] = pk2comp(100, 10, 0.1, 0.05, "
            "0.03, 0:4:48)",
            (-1, 2), "سلامت و اپیدمیولوژی"),
    }
