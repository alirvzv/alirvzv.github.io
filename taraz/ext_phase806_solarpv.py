"""Phase 806: solarpv -- single-diode photovoltaic module model.

solarpv(G, Tcell, params) with params = [IL I0 Rs Rsh n Ns alpha]
at reference 1000 W/m2 and 25 C (alpha, the relative current
temperature coefficient, is optional).  Photocurrent scales with
irradiance and temperature; saturation current follows the usual
bandgap law (Eg = 1.12 eV).  The I-V curve uses the explicit
Lambert-W solution of the single-diode equation, Voc by
bisection and the maximum power point by golden-section search.
Defaults describe a typical 60-cell module (~300 W).
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def solarpv(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "solarpv دو یا سه ورودی می‌خواهد: [curve, info] = "
                "solarpv(G, Tcell, params)")
        try:
            g_irr = float(H["scalar"](a[0]))
            t_cell = float(H["scalar"](a[1]))
        except (EvalError, TypeError, ValueError):
            raise EvalError("solarpv: G و Tcell اسکالرند") \
                from None
        if not math.isfinite(g_irr) or g_irr < 0 or g_irr > 2000:
            raise EvalError("solarpv: تابش G میان ۰ و ۲۰۰۰ "
                            "وات بر متر مربع است")
        if not math.isfinite(t_cell) or not -50 <= t_cell <= 120:
            raise EvalError("solarpv: دمای سلول میان ‎-۵۰ و ۱۲۰ "
                            "درجه است")
        params = np.array([9.5, 5.4e-10, 0.3, 200.0, 1.1, 60.0,
                           0.0005])
        if len(a) == 3:
            try:
                given = np.asarray(H["as_array"](a[2]), dtype=float)
            except (EvalError, TypeError, ValueError):
                raise EvalError("solarpv: params بردار عددی است") \
                    from None
            if given.size not in (6, 7) or min(given.shape) != 1:
                raise EvalError(
                    "solarpv: params بردار [IL I0 Rs Rsh n Ns] "
                    "است و alpha اختیاری هفتم است")
            params[:given.size] = given.ravel()
        il_ref, i0_ref, rs, rsh, n_id, ns, alpha = params
        if il_ref <= 0 or i0_ref <= 0 or rs < 0 or rsh <= 0 \
                or not 0.5 <= n_id <= 3 or ns < 1 \
                or ns != int(ns) or not math.isfinite(alpha):
            raise EvalError(
                "solarpv: IL و I0 و Rsh مثبت، Rs نامنفی، n میان "
                "۰٫۵ و ۳ و Ns عدد صحیح مثبت است (Rsh می‌تواند "
                "Inf باشد)")
        k_ev = 8.617333e-5          # Boltzmann constant, eV/K
        t_k = t_cell + 273.15
        t_ref = 298.15
        il = il_ref * (g_irr / 1000.0) * (1 + alpha * (t_cell - 25))
        i0 = i0_ref * (t_k / t_ref) ** 3 * math.exp(
            1.12 / k_ev * (1.0 / t_ref - 1.0 / t_k))
        a_v = n_id * ns * k_ev * t_k    # modified ideality voltage

        def current(v):
            v = np.asarray(v, dtype=float)
            if rs == 0:
                out = il + i0 - i0 * np.exp(v / a_v)
                if math.isfinite(rsh):
                    out = out - v / rsh
                return out
            from scipy.special import lambertw
            if math.isinf(rsh):
                arg = (rs * i0 / a_v) * np.exp(
                    (rs * (il + i0) + v) / a_v)
                return il + i0 - (a_v / rs) * np.real(lambertw(arg))
            arg = (rs * i0 * rsh / (a_v * (rs + rsh))) * np.exp(
                rsh * (rs * (il + i0) + v) / (a_v * (rs + rsh)))
            return ((rsh * (il + i0) - v) / (rs + rsh)
                    - (a_v / rs) * np.real(lambertw(arg)))

        if il <= 0:
            curve = np.zeros((2, 3))
            row = {"voc": num(0), "isc": num(0), "vmpp": num(0),
                   "impp": num(0), "pmpp": num(0),
                   "fillFactor": num(0), "irradiance": num(g_irr),
                   "cellTemp": num(t_cell)}
            info = StructArray(list(row.keys()), [[row]])
            return multi_out(it, [curve, info])
        isc = float(current(0.0))
        lo, hi = 0.0, a_v * math.log(il / i0 + 1) + 1.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if float(current(mid)) > 0:
                lo = mid
            else:
                hi = mid
        voc = 0.5 * (lo + hi)
        # Golden-section maximum of P(V) on [0, Voc].
        gr = (math.sqrt(5) - 1) / 2
        x1, x2 = voc * (1 - gr), voc * gr
        f1 = x1 * float(current(x1))
        f2 = x2 * float(current(x2))
        lo_v, hi_v = 0.0, voc
        for _ in range(200):
            if hi_v - lo_v < 1e-12:
                break
            if f1 < f2:
                lo_v = x1
                x1, f1 = x2, f2
                x2 = lo_v + gr * (hi_v - lo_v)
                f2 = x2 * float(current(x2))
            else:
                hi_v = x2
                x2, f2 = x1, f1
                x1 = hi_v - gr * (hi_v - lo_v)
                f1 = x1 * float(current(x1))
        vmpp = 0.5 * (lo_v + hi_v)
        impp = float(current(vmpp))
        pmpp = vmpp * impp
        volts = np.linspace(0, voc, 101)
        amps = np.maximum(current(volts), 0.0)
        curve = np.column_stack([volts, amps, volts * amps])
        row = {
            "voc": num(voc),
            "isc": num(isc),
            "vmpp": num(vmpp),
            "impp": num(impp),
            "pmpp": num(pmpp),
            "fillFactor": num(pmpp / (voc * isc)
                              if voc * isc > 0 else 0.0),
            "irradiance": num(g_irr),
            "cellTemp": num(t_cell),
        }
        info = StructArray(list(row.keys()), [[row]])
        return multi_out(it, [curve, info])

    return {
        "solarpv": (
            solarpv,
            "[curve, info] = solarpv(G, Tcell, params)\n"
            "مدل تک‌دیودی ماژول فتوولتاییک: G تابش وات بر متر "
            "مربع و Tcell دمای سلول درجهٔ سانتی‌گراد است و params "
            "یعنی [IL I0 Rs Rsh n Ns] در مرجع ۱۰۰۰ وات و ۲۵ درجه "
            "(عضو هفتم اختیاری alpha ضریب دمایی نسبی جریان است؛ "
            "پیش‌فرض ماژول ۶۰ سلولی حدود ۳۰۰ وات). جریان نوری با "
            "تابش و دما و جریان اشباع با قانون گاف انرژی ۱٫۱۲ "
            "الکترون‌ولت مقیاس می‌شود؛ منحنی I-V از حل صریح "
            "لامبرت-W، Voc از دوبخشی و نقطهٔ توان بیشینه از "
            "جست‌وجوی بخش طلایی می‌آید. curve ستون‌های [V I P] در "
            "۱۰۱ نقطه و info مقادیر voc و isc و vmpp و impp و "
            "pmpp و ضریب پرشدگی را می‌دهد.\n"
            "مثال: [curve, info] = solarpv(1000, 25)",
            (-1, 2), "انرژی و محیط‌زیست"),
    }
