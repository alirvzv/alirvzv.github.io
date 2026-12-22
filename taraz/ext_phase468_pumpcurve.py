"""Phase 468: pumpcurve -- pump/system operating point.

Pump head curve H = H0 - k Q^2 (shutoff head H0, coefficient k)
against a system curve H = Hstatic + K Q^2 (static lift plus
friction).  The operating point is the analytic intersection.
Options:

  'Pumps', n        n identical pumps (default 1)
  'Config', s       'parallel' (default): H = H0 - k (Q/n)^2
                    'series':             H = n (H0 - k Q^2)
  'Efficiency', e   pump efficiency at the operating point: a
                    scalar in (0, 1], or a two-column table
                    [Q eta] interpolated linearly (per-pump flow
                    for parallel, total flow for series)
  'Density', rho    fluid density for shaft power (default 1000)

info carries the operating flow/head, hydraulic and shaft power,
the efficiency used, and the shutoff/runout reference points.
Units: Q m^3/s, H m, power W.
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
            raise EvalError(f"pumpcurve: {what} باید اسکالر حقیقی باشد")
        x = float(np.asarray(a, dtype=float).ravel()[0])
        if not math.isfinite(x):
            raise EvalError(f"pumpcurve: {what} باید متناهی باشد")
        return x

    def pumpcurve(it, a):
        if len(a) < 4 or len(a) % 2 == 1:
            raise EvalError(
                "pumpcurve چهار ورودی می‌خواهد: [Qop, Hop, info] = "
                "pumpcurve(H0, k, Hstatic, K) برای منحنی پمپ "
                "H = H0 - k Q^2 و منحنی سامانه H = Hstatic + K Q^2")
        h0 = scalar(a[0], "H0")
        k = scalar(a[1], "k")
        h_static = scalar(a[2], "Hstatic")
        k_sys = scalar(a[3], "K")
        opts = H["name_value"](
            "pumpcurve", a[4:],
            ["Pumps", "Config", "Efficiency", "Density"])
        n_pumps = 1
        if "Pumps" in opts:
            nf = scalar(opts["Pumps"], "Pumps")
            if nf != int(nf) or not 1 <= nf <= 100:
                raise EvalError("pumpcurve: Pumps عدد صحیح میان 1 "
                                "و 100 است")
            n_pumps = int(nf)
        config = opts.get("Config", "parallel")
        if not isinstance(config, str) \
                or config.strip().lower() not in ("parallel",
                                                  "series"):
            raise EvalError("pumpcurve: Config یکی از 'parallel' و "
                            "'series' است")
        config = config.strip().lower()
        rho = scalar(opts["Density"], "Density") \
            if "Density" in opts else 1000.0
        if h0 <= 0:
            raise EvalError("pumpcurve: هد قطع H0 باید مثبت باشد")
        if k <= 0 or k_sys < 0:
            raise EvalError("pumpcurve: k مثبت و K نامنفی است")
        if rho <= 0:
            raise EvalError("pumpcurve: Density باید مثبت باشد")

        # Combined pump curve H = A - B Q^2.
        if config == "parallel":
            a_head, b_coef = h0, k / n_pumps ** 2
        else:
            a_head, b_coef = n_pumps * h0, n_pumps * k
        if a_head <= h_static:
            raise EvalError(
                "pumpcurve: نقطهٔ کار نیست؛ هد قطع پمپ از هد "
                "استاتیک سامانه بیشتر نیست و جریانی برقرار نمی‌شود")
        q_op = math.sqrt((a_head - h_static) / (b_coef + k_sys))
        h_op = h_static + k_sys * q_op ** 2
        q_runout = math.sqrt(a_head / b_coef)  # H = 0 flow

        eta = float("nan")
        if "Efficiency" in opts:
            ev = opts["Efficiency"]
            ea = np.asarray(H["as_array"](ev), dtype=float) \
                if isinstance(ev, np.ndarray) else None
            if ea is not None and ea.size == 1:
                eta = float(ea.ravel()[0])
            elif ea is not None and ea.ndim == 2 \
                    and ea.shape[1] == 2 and ea.shape[0] >= 2:
                table = ea[np.argsort(ea[:, 0])]
                if np.any(np.diff(table[:, 0]) <= 0) \
                        or np.any(table[:, 1] <= 0) \
                        or np.any(table[:, 1] > 1):
                    raise EvalError(
                        "pumpcurve: جدول Efficiency ستون‌های "
                        "[Q eta] با Q صعودی و eta در (0,1] است")
                q_each = q_op / n_pumps if config == "parallel" \
                    else q_op
                eta = float(np.interp(q_each, table[:, 0],
                                      table[:, 1]))
            else:
                raise EvalError(
                    "pumpcurve: Efficiency اسکالر در (0,1] یا جدول "
                    "دوستونی [Q eta] است")
            if not 0 < eta <= 1:
                raise EvalError("pumpcurve: Efficiency در (0,1] است")

        p_hyd = rho * 9.81 * q_op * h_op
        p_shaft = p_hyd / eta if math.isfinite(eta) else float("nan")
        fields = ["Qop", "Hop", "config", "nPumps", "shutoffHead",
                  "runoutFlow", "efficiency", "hydraulicPower",
                  "shaftPower"]
        row = {
            "Qop": num(q_op),
            "Hop": num(h_op),
            "config": config,
            "nPumps": num(n_pumps),
            "shutoffHead": num(a_head),
            "runoutFlow": num(q_runout),
            "efficiency": num(eta),
            "hydraulicPower": num(p_hyd),
            "shaftPower": num(p_shaft),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(q_op), num(h_op), info])

    return {"pumpcurve": (
        pumpcurve,
        "[Qop, Hop, info] = pumpcurve(H0, k, Hstatic, K, ...)\n"
        "نقطهٔ کار پمپ: تقاطع منحنی پمپ H = H0 - k Q^2 با منحنی "
        "سامانه H = Hstatic + K Q^2. گزینه‌ها: 'Pumps' شمار "
        "پمپ‌های همسان، 'Config' برابر 'parallel' (پیش‌فرض) یا "
        "'series'، 'Efficiency' بازده اسکالر یا جدول [Q eta]، و "
        "'Density' چگالی برای توان محور. info دبی و هد نقطهٔ کار، "
        "هد قطع، دبی انتهایی، توان هیدرولیکی و توان محور را "
        "می‌دهد.\n"
        "مثال: [Qop, Hop, info] = pumpcurve(50, 2000, 10, 3000, "
        "'Efficiency', 0.75)",
        (-1, 3), "جعبه‌ابزار مهندسی صنایع")}
