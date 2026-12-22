"""Phase 467: pipeflow -- pipe pressure drop with Colebrook friction.

[dp, info] = pipeflow(Q, D, L, rho, mu, roughness) computes the
mean velocity, Reynolds number, Darcy friction factor and pressure
drop for steady incompressible flow in a circular pipe:

  laminar (Re < 2300):      f = 64/Re (Hagen-Poiseuille)
  turbulent (Re > 4000):    Colebrook equation, solved by fixed
                            point iteration from the Haaland start
  transition:               Colebrook value, flagged in info.regime

dp = (f L/D + sum K) rho V^2 / 2 + rho g dz, with optional minor
loss coefficient 'MinorK' and elevation rise 'Elevation' (dz > 0
uphill).  SI units: Q m^3/s, D and L and roughness m, rho kg/m^3,
mu Pa s, dp Pa.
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
            raise EvalError(f"pipeflow: {what} باید اسکالر حقیقی باشد")
        x = float(np.asarray(a, dtype=float).ravel()[0])
        if not math.isfinite(x):
            raise EvalError(f"pipeflow: {what} باید متناهی باشد")
        return x

    def colebrook(re, rel_rough):
        # Haaland explicit start, then fixed-point on
        # 1/sqrt(f) = -2 log10(eps/(3.7D) + 2.51/(Re sqrt(f))).
        inv = -1.8 * math.log10((rel_rough / 3.7) ** 1.11
                                + 6.9 / re)
        for _ in range(100):
            new = -2.0 * math.log10(rel_rough / 3.7
                                    + 2.51 * inv / re)
            if abs(new - inv) < 1e-13:
                inv = new
                break
            inv = new
        return 1.0 / inv ** 2

    def pipeflow(it, a):
        if len(a) < 6 or len(a) % 2 == 1:
            raise EvalError(
                "pipeflow شش ورودی می‌خواهد: [dp, info] = "
                "pipeflow(Q, D, L, rho, mu, roughness) با گزینه‌های "
                "'MinorK' و 'Elevation'")
        q = scalar(a[0], "Q")
        d = scalar(a[1], "D")
        length = scalar(a[2], "L")
        rho = scalar(a[3], "rho")
        mu = scalar(a[4], "mu")
        rough = scalar(a[5], "roughness")
        opts = H["name_value"]("pipeflow", a[6:],
                               ["MinorK", "Elevation"])
        minor_k = scalar(opts["MinorK"], "MinorK") \
            if "MinorK" in opts else 0.0
        dz = scalar(opts["Elevation"], "Elevation") \
            if "Elevation" in opts else 0.0
        if q <= 0:
            raise EvalError("pipeflow: دبی Q باید مثبت باشد")
        if d <= 0 or length < 0:
            raise EvalError("pipeflow: قطر D مثبت و طول L نامنفی است")
        if rho <= 0 or mu <= 0:
            raise EvalError("pipeflow: چگالی و گرانروی مثبت‌اند")
        if rough < 0 or rough >= d / 2:
            raise EvalError("pipeflow: زبری میان صفر و نصف قطر است")
        if minor_k < 0:
            raise EvalError("pipeflow: MinorK نامنفی است")

        area = math.pi * d ** 2 / 4.0
        vel = q / area
        re = rho * vel * d / mu
        rel = rough / d
        if re < 2300:
            fric = 64.0 / re
            regime = "laminar"
        elif re > 4000:
            fric = colebrook(re, rel)
            regime = "turbulent"
        else:
            fric = colebrook(re, rel)
            regime = "transition"
        dyn = 0.5 * rho * vel ** 2
        dp_fric = fric * (length / d) * dyn
        dp_minor = minor_k * dyn
        dp_elev = rho * 9.81 * dz
        dp = dp_fric + dp_minor + dp_elev
        fields = ["velocity", "Re", "frictionFactor", "regime",
                  "dpFriction", "dpMinor", "dpElevation",
                  "headLoss", "relativeRoughness"]
        row = {
            "velocity": num(vel),
            "Re": num(re),
            "frictionFactor": num(fric),
            "regime": regime,
            "dpFriction": num(dp_fric),
            "dpMinor": num(dp_minor),
            "dpElevation": num(dp_elev),
            "headLoss": num(dp / (rho * 9.81)),
            "relativeRoughness": num(rel),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(dp), info])

    return {"pipeflow": (
        pipeflow,
        "[dp, info] = pipeflow(Q, D, L, rho, mu, roughness, ...)\n"
        "افت فشار جریان پایای تراکم‌ناپذیر در لولهٔ دایره‌ای "
        "(واحد SI): سرعت میانگین، عدد رینولدز، ضریب اصطکاک دارسی "
        "(آرام: 64/Re؛ آشفته: معادلهٔ کولبروک با تکرار از حدس "
        "هالند) و افت فشار دارسی-وایسباخ. گزینه‌ها: 'MinorK' مجموع "
        "ضرایب افت موضعی و 'Elevation' اختلاف ارتفاع (مثبت یعنی "
        "سربالایی). info رژیم جریان، اجزای افت و افت هد را می‌دهد.\n"
        "مثال: [dp, info] = pipeflow(0.01, 0.1, 100, 1000, 0.001, "
        "0.000045)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
