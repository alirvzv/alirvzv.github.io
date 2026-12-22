"""Phase 469: reactorcstr -- CSTR steady states and stability.

First-order reaction A -> products in a continuous stirred-tank
reactor with Arrhenius rate k(T) = k0 exp(-EaR/T), heat of reaction
dH (negative for exothermic), feed temperature T0 and a cooling
jacket UA to coolant at Tc:

  0 = q (CA0 - CA) - V k(T) CA
  0 = q rhoCp (T0 - T) + V (-dH) k(T) CA - UA (T - Tc)

Eliminating CA = CA0 / (1 + tau k(T)) leaves one equation in T,
whose every root in the physical range is found by a fine scan
plus bisection -- so multiple steady states (ignition/extinction)
are all reported, each classified stable or unstable from the
eigenvalues of the 2x2 Jacobian of the dynamic balances.

Name-value inputs: 'V' (1), 'q', 'CA0', 'T0', 'k0', 'EaR' (the
last five required), 'dH' (0), 'rhoCp' (4000), 'UA' (0),
'Tc' (defaults to T0).  Consistent units, T in kelvin.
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
                f"reactorcstr: {what} باید اسکالر حقیقی باشد")
        x = float(np.asarray(a, dtype=float).ravel()[0])
        if not math.isfinite(x):
            raise EvalError(f"reactorcstr: {what} باید متناهی باشد")
        return x

    def reactorcstr(it, a):
        opts = H["name_value"](
            "reactorcstr", a,
            ["V", "q", "CA0", "T0", "k0", "EaR", "dH", "rhoCp",
             "UA", "Tc"])
        for req in ("q", "CA0", "T0", "k0", "EaR"):
            if req not in opts:
                raise EvalError(
                    f"reactorcstr: ورودی '{req}' لازم است؛ نمونه: "
                    "reactorcstr('q', 0.01, 'CA0', 1, 'T0', 300, "
                    "'k0', 2.55e10, 'EaR', 10000, 'dH', -800000, "
                    "'UA', 12)")
        vol = scalar(opts["V"], "V") if "V" in opts else 1.0
        q = scalar(opts["q"], "q")
        ca0 = scalar(opts["CA0"], "CA0")
        t0 = scalar(opts["T0"], "T0")
        k0 = scalar(opts["k0"], "k0")
        ear = scalar(opts["EaR"], "EaR")
        dh = scalar(opts["dH"], "dH") if "dH" in opts else 0.0
        rhocp = scalar(opts["rhoCp"], "rhoCp") \
            if "rhoCp" in opts else 4000.0
        ua = scalar(opts["UA"], "UA") if "UA" in opts else 0.0
        tc = scalar(opts["Tc"], "Tc") if "Tc" in opts else t0
        if vol <= 0 or q <= 0:
            raise EvalError("reactorcstr: V و q باید مثبت باشند")
        if ca0 <= 0 or k0 <= 0 or ear < 0:
            raise EvalError("reactorcstr: CA0 و k0 مثبت و EaR "
                            "نامنفی است")
        if t0 <= 0 or tc <= 0:
            raise EvalError("reactorcstr: دماها بر حسب کلوین و "
                            "مثبت‌اند")
        if rhocp <= 0 or ua < 0:
            raise EvalError("reactorcstr: rhoCp مثبت و UA نامنفی است")

        tau = vol / q
        beta = ua / (vol * rhocp)          # cooling rate, 1/time
        heat = -dh / rhocp                 # K per unit conc. reacted
        dt_ad = heat * ca0                 # adiabatic rise (signed)

        def rate(t):
            return k0 * math.exp(-ear / t) if ear > 0 else k0

        def balance(t):
            k = rate(t)
            ca = ca0 / (1.0 + tau * k)
            return (t0 - t) / tau + heat * k * ca - beta * (t - tc)

        t_lo = max(1.0, min(t0, tc) - 100.0)
        t_hi = max(t0, tc) + abs(dt_ad) + 200.0
        grid = np.linspace(t_lo, t_hi, 20001)
        kk = k0 * np.exp(-ear / grid) if ear > 0 \
            else np.full_like(grid, k0)
        ca_g = ca0 / (1.0 + tau * kk)
        f_g = (t0 - grid) / tau + heat * kk * ca_g \
            - beta * (grid - tc)
        roots = []
        for i in range(len(grid) - 1):
            if f_g[i] == 0.0:
                roots.append(float(grid[i]))
            elif f_g[i] * f_g[i + 1] < 0:
                lo, hi = float(grid[i]), float(grid[i + 1])
                flo = balance(lo)
                for _ in range(200):
                    mid = 0.5 * (lo + hi)
                    fm = balance(mid)
                    if flo * fm <= 0:
                        hi = mid
                    else:
                        lo, flo = mid, fm
                    if hi - lo < 1e-12:
                        break
                roots.append(0.5 * (lo + hi))
        # Deduplicate roots closer than 1e-6 K.
        roots = sorted(roots)
        uniq = []
        for r in roots:
            if not uniq or r - uniq[-1] > 1e-6:
                uniq.append(r)
        if not uniq:
            raise EvalError("reactorcstr: حالت پایایی در بازهٔ "
                            "فیزیکی دما یافت نشد")

        cas, convs, stables, max_eigs, resids = [], [], [], [], []
        for t in uniq:
            k = rate(t)
            ca = ca0 / (1.0 + tau * k)
            dkdt = k * ear / t ** 2
            jac = np.array([
                [-1.0 / tau - k, -ca * dkdt],
                [heat * k,
                 -1.0 / tau - beta + heat * ca * dkdt]])
            eigs = np.linalg.eigvals(jac)
            max_real = float(np.max(eigs.real))
            cas.append(ca)
            convs.append(1.0 - ca / ca0)
            stables.append(max_real < 0)
            max_eigs.append(max_real)
            resids.append(abs(balance(t)))
        fields = ["T", "CA", "conversion", "stable", "maxEigenReal",
                  "residual", "nSteady", "tau"]
        row = {
            "T": np.array(uniq, dtype=float).reshape(-1, 1),
            "CA": np.array(cas, dtype=float).reshape(-1, 1),
            "conversion": np.array(convs, dtype=float).reshape(-1, 1),
            "stable": np.array(stables, dtype=bool).reshape(-1, 1),
            "maxEigenReal": np.array(max_eigs,
                                     dtype=float).reshape(-1, 1),
            "residual": np.array(resids, dtype=float).reshape(-1, 1),
            "nSteady": num(len(uniq)),
            "tau": num(tau),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [np.array(uniq, dtype=float).reshape(-1, 1), info])

    return {"reactorcstr": (
        reactorcstr,
        "[Tss, info] = reactorcstr('q', q, 'CA0', CA0, 'T0', T0, "
        "'k0', k0, 'EaR', EaR, ...)\n"
        "حالت‌های پایای راکتور CSTR با واکنش مرتبهٔ اول و نرخ "
        "آرنیوس k = k0 exp(-EaR/T): همهٔ ریشه‌های موازنهٔ انرژی "
        "(پس از حذف CA) با پویش ریز و نصف‌کردن یافت می‌شوند تا "
        "چندگانگی اشتعال/خاموشی از دست نرود، و پایداری هر حالت از "
        "مقادیر ویژهٔ ژاکوبین موازنه‌های دینامیکی تعیین می‌شود. "
        "گزینه‌ها: 'V' حجم (1)، 'dH' گرمای واکنش (منفی یعنی "
        "گرمازا)، 'rhoCp' (4000)، 'UA' ضریب سرمایش ژاکت، 'Tc' "
        "دمای خنک‌کننده (پیش‌فرض T0). info غلظت، تبدیل، پایداری و "
        "بزرگ‌ترین بخش حقیقی مقدار ویژه را برای هر حالت می‌دهد.\n"
        "مثال: [Tss, info] = reactorcstr('q', 0.01, 'CA0', 1, "
        "'T0', 300, 'k0', 2.55e10, 'EaR', 10000, 'dH', -800000, "
        "'UA', 12)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
