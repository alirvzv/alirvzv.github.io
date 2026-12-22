"""Phase 382: orbit -- Keplerian two-body propagation.

Universal-variable formulation (Bate-Mueller-White): one Newton
solve on the universal Kepler equation per output time handles
elliptic, parabolic and hyperbolic orbits with the same code,
using Stumpff functions c2/c3.  info carries the orbital elements
(semi-major axis, eccentricity, period, specific energy, angular
momentum magnitude, periapsis/apoapsis).  An optional 'J2' numeric
mode propagates with the oblateness perturbation by DOP853 for
comparison against the analytic solution.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"orbit: {what} باید بردار عددی باشد") \
                from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"orbit: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel().astype(float)

    def scalar(v, what):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"orbit: {what} باید اسکالر باشد") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"orbit: {what} باید متناهی باشد")
        return x

    def stumpff(z):
        if z > 1e-6:
            sz = math.sqrt(z)
            c2 = (1 - math.cos(sz)) / z
            c3 = (sz - math.sin(sz)) / sz ** 3
        elif z < -1e-6:
            sz = math.sqrt(-z)
            c2 = (math.cosh(sz) - 1) / (-z)
            c3 = (math.sinh(sz) - sz) / sz ** 3
        else:
            c2 = 0.5 - z / 24 + z * z / 720
            c3 = 1 / 6 - z / 120 + z * z / 5040
        return c2, c3

    def orbit(it, a):
        if len(a) < 4:
            raise EvalError("orbit چهار ورودی می‌خواهد: [t, Y, info]"
                            " = orbit(mu, r0, v0, tspan)")
        mu = scalar(a[0], "mu")
        if mu <= 0:
            raise EvalError("orbit: mu (پارامتر گرانشی) مثبت است")
        r0 = vec(a[1], "r0")
        v0 = vec(a[2], "v0")
        if len(r0) not in (2, 3) or len(v0) != len(r0):
            raise EvalError("orbit: r0 و v0 بردارهای هم‌اندازهٔ ۲ یا "
                            "۳بعدی‌اند")
        tspan = vec(a[3], "tspan")
        if len(tspan) < 2 or np.any(np.diff(tspan) == 0):
            raise EvalError("orbit: tspan دست‌کم دو زمان متفاوت "
                            "می‌خواهد")
        opts = H["name_value"]("orbit", a[4:], ["J2", "Re"])
        r0n = np.linalg.norm(r0)
        v0n = np.linalg.norm(v0)
        if r0n == 0:
            raise EvalError("orbit: r0 صفر نیست")
        energy = 0.5 * v0n ** 2 - mu / r0n
        alpha = 2 / r0n - v0n ** 2 / mu  # 1/a
        h_vec = np.cross(np.pad(r0, (0, 3 - len(r0))),
                         np.pad(v0, (0, 3 - len(v0))))
        h_mag = np.linalg.norm(h_vec)
        e_vec = np.cross(np.pad(v0, (0, 3 - len(v0))), h_vec) / mu \
            - np.pad(r0, (0, 3 - len(r0))) / r0n
        ecc = np.linalg.norm(e_vec)
        sma = 1 / alpha if alpha != 0 else math.inf
        period = 2 * math.pi * math.sqrt(sma ** 3 / mu) \
            if alpha > 0 else math.inf
        peri = h_mag ** 2 / (mu * (1 + ecc)) if h_mag > 0 else 0.0
        apo = h_mag ** 2 / (mu * (1 - ecc)) if ecc < 1 else math.inf

        if "J2" in opts:
            j2 = scalar(opts["J2"], "J2")
            re = scalar(opts["Re"], "Re") if "Re" in opts else 1.0
            if re <= 0:
                raise EvalError("orbit: Re مثبت است")
            if len(r0) != 3:
                raise EvalError("orbit: حالت J2 بردار سه‌بعدی "
                                "می‌خواهد")

            def f(t, y):
                r = y[:3]
                rn = np.linalg.norm(r)
                factor = 1.5 * j2 * mu * re ** 2 / rn ** 5
                acc = -mu * r / rn ** 3 + factor * np.array([
                    r[0] * (5 * r[2] ** 2 / rn ** 2 - 1),
                    r[1] * (5 * r[2] ** 2 / rn ** 2 - 1),
                    r[2] * (5 * r[2] ** 2 / rn ** 2 - 3)])
                return np.concatenate([y[3:], acc])
            from scipy.integrate import solve_ivp
            sol = solve_ivp(f, (tspan[0], tspan[-1]),
                            np.concatenate([r0, v0]),
                            method="DOP853", t_eval=tspan,
                            rtol=1e-11, atol=1e-13)
            if not sol.success:
                raise EvalError("orbit: انتشار عددی J2 ناتمام ماند")
            y_out = sol.y.T
            t_out = np.asarray(sol.t, dtype=float)
        else:
            sqrt_mu = math.sqrt(mu)
            vr0 = float(np.dot(r0, v0) / r0n)
            y_out = np.empty((len(tspan), 2 * len(r0)))
            for k, tq in enumerate(tspan):
                dt = tq - tspan[0]
                if dt == 0:
                    y_out[k] = np.concatenate([r0, v0])
                    continue
                # Initial guess for universal anomaly chi.
                if alpha > 1e-8:
                    chi = sqrt_mu * dt * alpha
                elif alpha < -1e-8:
                    sign = 1 if dt >= 0 else -1
                    denom = vr0 + sign * math.sqrt(-mu / alpha) \
                        * (1 - r0n * alpha)
                    chi = sign * math.sqrt(-1 / alpha) * math.log(
                        max((-2 * mu * alpha * dt) / denom, 1e-12)) \
                        if denom != 0 else sqrt_mu * dt / r0n
                else:
                    chi = sqrt_mu * dt / r0n
                for _ in range(100):
                    z = alpha * chi ** 2
                    c2, c3 = stumpff(z)
                    f_val = (r0n * vr0 / sqrt_mu) * chi ** 2 * c2 \
                        + (1 - alpha * r0n) * chi ** 3 * c3 \
                        + r0n * chi - sqrt_mu * dt
                    df = (r0n * vr0 / sqrt_mu) * chi * (1 - z * c3) \
                        + (1 - alpha * r0n) * chi ** 2 * c2 + r0n
                    step = f_val / df
                    chi -= step
                    if abs(step) < 1e-13:
                        break
                else:
                    raise EvalError("orbit: معادلهٔ کپلر همگرا نشد؛ "
                                    "زمان‌ها را بررسی کن")
                z = alpha * chi ** 2
                c2, c3 = stumpff(z)
                f_lag = 1 - chi ** 2 / r0n * c2
                g_lag = dt - chi ** 3 / sqrt_mu * c3
                r_vec = f_lag * r0 + g_lag * v0
                rn = np.linalg.norm(r_vec)
                if rn == 0:
                    raise EvalError("orbit: مدار به مرکز برخورد کرد")
                fdot = sqrt_mu / (rn * r0n) * chi * (z * c3 - 1)
                gdot = 1 - chi ** 2 / rn * c2
                v_vec = fdot * r0 + gdot * v0
                y_out[k] = np.concatenate([r_vec, v_vec])
            t_out = tspan
        fields = ["a", "e", "period", "energy", "h", "periapsis",
                  "apoapsis"]
        info = StructArray(fields, [[{
            "a": num(sma), "e": num(ecc), "period": num(period),
            "energy": num(energy), "h": num(h_mag),
            "periapsis": num(peri), "apoapsis": num(apo),
        }]])
        return multi_out(it, [t_out.reshape(-1, 1), y_out, info])

    return {"orbit": (
        orbit,
        "[t, Y, info] = orbit(mu, r0, v0, tspan)  یا  orbit(mu, "
        "r0, v0, tspan, 'J2', 1.0826e-3, 'Re', 6378)\n"
        "انتشار مدار کپلری دوبدنی با متغیر جهانی (بیضوی، سهموی و "
        "هذلولی با یک کد و توابع Stumpff)؛ Y سطرها [r v] در زمان‌های "
        "tspan و info عناصر مداری a و e و period و energy و h و "
        "periapsis و apoapsis است. با 'J2' انتشار عددی با آشفتگی "
        "پخشدگی زمین (DOP853) انجام می‌شود.\n"
        "مثال: [t, Y, info] = orbit(398600, [7000; 0; 0], "
        "[0; 7.546; 0], linspace(0, 5828, 50))",
        (-1, 3), "حساب عددی")}
