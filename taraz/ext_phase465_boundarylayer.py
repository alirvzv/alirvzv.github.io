"""Phase 465: boundarylayer -- Blasius laminar boundary layer.

Solves the Blasius similarity equation f''' + (1/2) f f'' = 0 with
f(0) = f'(0) = 0 and f'(inf) = 1 by shooting: RK4 integration with
a secant iteration on the wall value f''(0) (the classic constant
0.332057...).  Returns the similarity profile eta, f'(eta) = u/U,
and integral thicknesses and skin friction, both as the universal
coefficients (delta*/x = 1.7208/sqrt(Re_x), theta/x =
0.6641/sqrt(Re_x), cf = 0.6641/sqrt(Re_x)) and, when Re_x is
given, evaluated at that Reynolds number.  eta = y sqrt(U/(nu x)).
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
                f"boundarylayer: {what} باید اسکالر حقیقی باشد")
        return float(np.asarray(a, dtype=float).ravel()[0])

    def integrate(s, eta_max, h):
        """RK4 for [f, f', f''] with f''(0) = s; returns the grid
        and the three solution arrays."""
        n = int(round(eta_max / h))
        eta = np.linspace(0.0, eta_max, n + 1)
        f = np.empty(n + 1)
        fp = np.empty(n + 1)
        fpp = np.empty(n + 1)
        y0, y1, y2 = 0.0, 0.0, s
        f[0], fp[0], fpp[0] = y0, y1, y2

        def rhs(a, b, c):
            return b, c, -0.5 * a * c

        for i in range(n):
            k1 = rhs(y0, y1, y2)
            k2 = rhs(y0 + 0.5 * h * k1[0], y1 + 0.5 * h * k1[1],
                     y2 + 0.5 * h * k1[2])
            k3 = rhs(y0 + 0.5 * h * k2[0], y1 + 0.5 * h * k2[1],
                     y2 + 0.5 * h * k2[2])
            k4 = rhs(y0 + h * k3[0], y1 + h * k3[1],
                     y2 + h * k3[2])
            y0 += h / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            y1 += h / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            y2 += h / 6.0 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
            f[i + 1], fp[i + 1], fpp[i + 1] = y0, y1, y2
        return eta, f, fp, fpp

    def boundarylayer(it, a):
        if len(a) > 2:
            raise EvalError(
                "boundarylayer حداکثر دو ورودی می‌خواهد: "
                "[eta, fp, info] = boundarylayer(Re, etaMax)؛ هر دو "
                "اختیاری‌اند")
        re = scalar(a[0], "Re") if len(a) >= 1 else None
        eta_max = scalar(a[1], "etaMax") if len(a) == 2 else 10.0
        if re is not None and not (re > 0 and math.isfinite(re)):
            raise EvalError("boundarylayer: Re باید مثبت و متناهی "
                            "باشد")
        if not 6.0 <= eta_max <= 20.0:
            raise EvalError("boundarylayer: etaMax میان 6 و 20 است "
                            "تا شرط f'(etaMax)=1 معنا داشته باشد")
        h = 0.002
        # Secant shooting on s = f''(0) so that f'(eta_max) = 1.
        s0, s1 = 0.30, 0.36
        g0 = integrate(s0, eta_max, h)[2][-1] - 1.0
        for _ in range(50):
            eta, f, fp, fpp = integrate(s1, eta_max, h)
            g1 = fp[-1] - 1.0
            if abs(g1) < 1e-12:
                break
            s_new = s1 - g1 * (s1 - s0) / (g1 - g0)
            s0, g0, s1 = s1, g1, s_new
        else:
            raise EvalError("boundarylayer: تیراندازی همگرا نشد")
        s = s1
        eta, f, fp, fpp = integrate(s, eta_max, h)

        # Integral thicknesses (coefficients of 1/sqrt(Re_x)) and
        # the 99% thickness by linear interpolation of f' = 0.99.
        dstar = float(np.trapz(1.0 - fp, eta))
        theta = float(np.trapz(fp * (1.0 - fp), eta))
        idx = int(np.argmax(fp >= 0.99))
        eta99 = float(eta[idx - 1] + (0.99 - fp[idx - 1])
                      * (eta[idx] - eta[idx - 1])
                      / (fp[idx] - fp[idx - 1]))
        cf_coef = 2.0 * s
        root_re = math.sqrt(re) if re is not None else float("nan")
        fields = ["fpp0", "deltaStarCoef", "thetaCoef", "cfCoef",
                  "eta99", "shapeFactor", "Re", "cf",
                  "delta99OverX", "deltaStarOverX", "thetaOverX"]
        row = {
            "fpp0": num(s),
            "deltaStarCoef": num(dstar),
            "thetaCoef": num(theta),
            "cfCoef": num(cf_coef),
            "eta99": num(eta99),
            "shapeFactor": num(dstar / theta),
            "Re": num(re if re is not None else float("nan")),
            "cf": num(cf_coef / root_re),
            "delta99OverX": num(eta99 / root_re),
            "deltaStarOverX": num(dstar / root_re),
            "thetaOverX": num(theta / root_re),
        }
        info = StructArray(fields, [[row]])
        # Return a readable profile: every 25th point (dEta = 0.05).
        sel = slice(None, None, 25)
        return multi_out(it, [eta[sel].reshape(-1, 1),
                              fp[sel].reshape(-1, 1), info])

    return {"boundarylayer": (
        boundarylayer,
        "[eta, fp, info] = boundarylayer(Re, etaMax)\n"
        "حل بلازیوس لایهٔ مرزی آرام روی صفحهٔ تخت: معادلهٔ تشابهی "
        "f''' + (1/2) f f'' = 0 با تیراندازی و RK4 حل می‌شود و "
        "پروفایل fp = u/U بر حسب eta = y sqrt(U/(nu x)) برمی‌گردد. "
        "info ثابت f''(0)، ضرایب ضخامت جابه‌جایی و اندازه‌حرکت و "
        "اصطکاک پوسته‌ای (بر حسب 1/sqrt(Re))، eta99 و ضریب شکل را "
        "می‌دهد و اگر Re_x داده شود cf و نسبت ضخامت‌ها به x را در "
        "همان رینولدز نیز حساب می‌کند. etaMax پیش‌فرض 10 است.\n"
        "مثال: [eta, fp, info] = boundarylayer(1e5)",
        (-1, 3), "حساب عددی")}
