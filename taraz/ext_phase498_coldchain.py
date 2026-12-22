"""Phase 498: cold-chain shelf-life accounting (Q10 + MKT).

A shipment sees temperature segments [hours, tempC].  Degradation
follows the Q10 rule: at temperature T the ageing rate relative to
Tref is Q10^((T-Tref)/10), so equivalent age at Tref is the sum of
hours*rate and remaining shelf life is shelfLifeRef - equivalent
age.  Mean kinetic temperature uses the Arrhenius form with
activation energy Ea (default 83.144 kJ/mol, the pharma convention):

    MKT = -(Ea/R) / ln( sum t_i exp(-Ea/(R*T_i)) / sum t_i ),  kelvin.

Also reported: time above a threshold, quality retained
exp(-equivalentAge/shelfLifeRef) as a first-order decay proxy, and
the uniform extra cooling (degrees) that would exactly preserve the
full shelf life, found by bisection when the load would spoil.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def coldchain(it, a):
        if len(a) not in (4, 5, 6):
            raise EvalError(
                "coldchain چهار تا شش ورودی می‌خواهد: "
                "[remaining, info] = coldchain(segments, shelfLifeRef, "
                "Tref, Q10, threshold, Ea)")
        try:
            seg = H["as_array"](a[0])
        except EvalError:
            raise EvalError("coldchain: segments باید ماتریس عددی باشد")
        if isinstance(seg, str) or seg.dtype == object:
            raise EvalError("coldchain: segments باید ماتریس عددی باشد")
        seg = np.asarray(seg, dtype=float)
        if seg.ndim != 2 or seg.shape[1] != 2 or seg.shape[0] == 0:
            raise EvalError(
                "coldchain: هر سطر segments دو ستون دارد: ساعت و دمای "
                "سانتی‌گراد")
        if not np.all(np.isfinite(seg)):
            raise EvalError("coldchain: درایه‌های segments متناهی‌اند")
        hours, temps = seg[:, 0], seg[:, 1]
        if np.any(hours < 0) or hours.sum() <= 0:
            raise EvalError("coldchain: مدت قطعه‌ها نامنفی و مجموع مثبت است")
        if np.any(temps <= -273.15):
            raise EvalError("coldchain: دما بالاتر از صفر مطلق است")
        try:
            shelf = float(H["scalar"](a[1]))
            tref = float(H["scalar"](a[2]))
            q10 = float(H["scalar"](a[3]))
            threshold = float(H["scalar"](a[4])) if len(a) >= 5 else tref
            ea = float(H["scalar"](a[5])) if len(a) >= 6 else 83144.0
        except EvalError:
            raise EvalError(
                "coldchain: shelfLifeRef و Tref و Q10 و threshold و Ea "
                "اسکالرند") from None
        if not all(math.isfinite(v)
                   for v in (shelf, tref, q10, threshold, ea)):
            raise EvalError("coldchain: ورودی‌ها متناهی‌اند")
        if shelf <= 0:
            raise EvalError(
                "coldchain: shelfLifeRef عمر مفید در دمای مرجع و مثبت است")
        if q10 <= 0 or ea <= 0:
            raise EvalError("coldchain: Q10 و Ea باید مثبت باشند")

        def equiv_age(cooling):
            return float(np.sum(
                hours * q10 ** ((temps - cooling - tref) / 10.0)))

        age = equiv_age(0.0)
        remaining = shelf - age
        kelvin = temps + 273.15
        R = 8.314462618
        mkt_k = -(ea / R) / math.log(
            float(np.sum(hours * np.exp(-ea / (R * kelvin))))
            / float(hours.sum()))
        mkt = mkt_k - 273.15
        above = float(hours[temps > threshold].sum())
        quality = math.exp(-age / shelf)
        # Uniform extra cooling that makes equivalent age exactly the
        # shelf life (only meaningful when the load would spoil).
        if remaining >= 0:
            cooling = 0.0
        else:
            lo, hi = 0.0, 200.0
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if equiv_age(mid) > shelf:
                    lo = mid
                else:
                    hi = mid
            cooling = hi
        info = H["StructArray"](
            ["equivalentAge", "meanKineticTemp", "maxTemp", "totalHours",
             "timeAboveThreshold", "qualityRetained", "spoiled",
             "requiredCoolingDeg", "ageingRateAvg"],
            [[{"equivalentAge": np.array([[age]]),
               "meanKineticTemp": np.array([[mkt]]),
               "maxTemp": np.array([[float(temps.max())]]),
               "totalHours": np.array([[float(hours.sum())]]),
               "timeAboveThreshold": np.array([[above]]),
               "qualityRetained": np.array([[quality]]),
               "spoiled": H["logical_scalar"](remaining < 0),
               "requiredCoolingDeg": np.array([[cooling]]),
               "ageingRateAvg": np.array([[age / float(hours.sum())]])}]])
        return H["multi_out"](it, [np.array([[remaining]]), info])

    help_text = (
        "[remaining, info] = coldchain(segments, shelfLifeRef, Tref, "
        "Q10, threshold, Ea)\n"
        "حساب عمر مفید زنجیرهٔ سرد: محموله قطعه‌های دمایی segments را "
        "می‌بیند (هر سطر: ساعت و دمای سانتی‌گراد). فرسایش از قاعدهٔ Q10 "
        "پیروی می‌کند: نرخ پیری در دمای T نسبت به Tref برابر "
        "Q10^((T-Tref)/10) است، پس سن معادل در دمای مرجع مجموع ساعت "
        "ضرب در نرخ است و عمر باقی‌مانده shelfLifeRef منهای سن معادل. "
        "دمای جنبشی میانگین با فرم آرنیوس و انرژی فعال‌سازی Ea "
        "(پیش‌فرض 83144 ژول بر مول، قرارداد دارویی) حساب می‌شود. info "
        "سن معادل، دمای جنبشی میانگین، بیشینهٔ دما، مدت بالای آستانهٔ "
        "threshold، کیفیت مانده و سرمایش یکنواخت اضافی لازم برای نجات "
        "بار فسادپذیر را دارد. خروجی تکی همان remaining به ساعت است و "
        "منفی یعنی بار فاسد شده است.\n"
        "مثال: [remaining, info] = coldchain([10 4; 2 12; 20 4], "
        "100, 4, 2.5, 8)")
    return {"coldchain": (coldchain, help_text, (-1, 2),
                          "جعبه‌ابزار مهندسی صنایع")}
