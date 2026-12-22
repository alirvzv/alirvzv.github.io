"""Phase 728: teleop -- teleoperation under communication delay.

[t, master, slave, info] = teleop(delay) simulates a master
trajectory driving a 1-DOF slave J*y'' + b*y' = u through a
round-trip delay: the PD controller sees the master command and
the slave state delayed by `delay` seconds (ring buffers, exact
for delay a multiple of Dt).  Method 'smith' adds a Smith
predictor: an internal delay-free model of the slave corrects the
delayed measurement, removing the delay from the loop when the
model matches.  Options: Kp, Kd, Inertia, Damping, Trajectory
'step'|'sine', Amplitude, Frequency, Duration, Dt.  info: RMS and
peak tracking error, and the loop's delay margin -- phase margin
over gain-crossover frequency of L(s) = (Kp + Kd s)/(J s^2 + b s)
-- beyond which the direct loop is provably unstable.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def opts_of(a, idx, name, allowed):
        rest = a[idx:]
        if not rest:
            return {}
        if len(rest) == 1 and isinstance(rest[0], StructArray):
            if rest[0].size != 1:
                raise EvalError(f"{name}: opts ساختار اسکالر است")
            out = {}
            for k, v in rest[0].data[0][0].items():
                canon = next((c for c in allowed
                              if c.lower() == k.lower()), None)
                if canon is None:
                    raise EvalError(f"{name}: گزینهٔ ناشناخته: {k}")
                out[canon] = v
            return out
        return H["name_value"](name, rest, allowed)

    def teleop(it, a):
        name = "teleop"
        if len(a) < 1:
            raise EvalError(
                "teleop تأخیر می‌خواهد: "
                "[t, master, slave, info] = teleop(0.2)")
        delay = float(H["scalar"](a[0]))
        if not math.isfinite(delay) or delay < 0:
            raise EvalError("teleop: تأخیر نامنفی است")
        opts = opts_of(a, 1, name,
                       ["Kp", "Kd", "Inertia", "Damping", "Method",
                        "Trajectory", "Amplitude", "Frequency",
                        "Duration", "Dt"])
        par = {"Kp": 20.0, "Kd": 4.0, "Inertia": 1.0,
               "Damping": 0.2, "Amplitude": 1.0, "Frequency": 0.5,
               "Duration": 10.0, "Dt": 0.001}
        for key in par:
            if key in opts:
                par[key] = float(H["scalar"](opts[key]))
        if par["Kp"] <= 0 or par["Kd"] < 0 or par["Inertia"] <= 0 \
                or par["Damping"] < 0 or par["Duration"] <= 0 \
                or par["Dt"] <= 0 or par["Frequency"] < 0 \
                or not all(math.isfinite(v) for v in par.values()):
            raise EvalError("teleop: پارامترها بیرون بازهٔ مجازند")
        method = "direct"
        if "Method" in opts:
            t = H["text_of"](opts["Method"])
            if t is None or t.strip().lower() not in ("direct",
                                                      "smith"):
                raise EvalError(
                    "teleop: Method یکی از 'direct' و 'smith' است")
            method = t.strip().lower()
        trajectory = "step"
        if "Trajectory" in opts:
            t = H["text_of"](opts["Trajectory"])
            if t is None or t.strip().lower() not in ("step", "sine"):
                raise EvalError(
                    "teleop: Trajectory یکی از 'step' و 'sine' است")
            trajectory = t.strip().lower()
        dt = par["Dt"]
        steps = int(round(par["Duration"] / dt))
        if steps < 1 or steps > 2_000_000:
            raise EvalError("teleop: شمار گام‌ها بیرون بازه است")
        delay_steps = int(round(delay / dt))

        def master_at(k):
            if k < 0:
                return 0.0
            tk = k * dt
            if trajectory == "step":
                return par["Amplitude"] if tk >= 1.0 else 0.0
            return par["Amplitude"] * math.sin(
                2 * math.pi * par["Frequency"] * tk)

        # Delay margin from the loop transfer function: solve
        # |L(jw)| = 1 by bisection, phase margin / w.
        def loop_mag(w):
            num_ = math.hypot(par["Kp"], par["Kd"] * w)
            den = w * math.hypot(par["Damping"], par["Inertia"] * w)
            return num_ / den if den else math.inf

        lo, hi = 1e-9, 1e7
        for _ in range(200):
            mid = math.sqrt(lo * hi)
            if loop_mag(mid) > 1:
                lo = mid
            else:
                hi = mid
        w_cross = math.sqrt(lo * hi)
        phase = math.atan2(par["Kd"] * w_cross, par["Kp"]) \
            - math.pi / 2 - math.atan2(par["Inertia"] * w_cross,
                                       par["Damping"]) \
            if par["Damping"] > 0 else \
            math.atan2(par["Kd"] * w_cross, par["Kp"]) - math.pi
        phase_margin = math.pi + phase
        delay_margin = phase_margin / w_cross \
            if phase_margin > 0 else 0.0

        state = np.zeros(2)        # slave [y, y']
        model = np.zeros(2)        # Smith internal model, delay-free
        model_delayed_hist = [np.zeros(2)]
        slave_hist = [state.copy()]
        master_out = np.zeros(steps + 1)
        slave_out = np.zeros(steps + 1)
        master_out[0] = master_at(0)

        def deriv(s, u):
            return np.array([s[1], (u - par["Damping"] * s[1])
                             / par["Inertia"]])

        def rk4(s, u):
            k1 = deriv(s, u)
            k2 = deriv(s + 0.5 * dt * k1, u)
            k3 = deriv(s + 0.5 * dt * k2, u)
            k4 = deriv(s + dt * k3, u)
            return s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

        for k in range(steps):
            cmd = master_at(k - delay_steps)
            delayed = slave_hist[max(0, k - delay_steps)]
            if method == "smith":
                model_delayed = model_delayed_hist[
                    max(0, k - delay_steps)]
                feedback = model + (delayed - model_delayed)
            else:
                feedback = delayed
            u = par["Kp"] * (cmd - feedback[0]) \
                - par["Kd"] * feedback[1]
            state = rk4(state, u)
            if method == "smith":
                model = rk4(model, u)
                model_delayed_hist.append(model.copy())
            slave_hist.append(state.copy())
            master_out[k + 1] = master_at(k + 1)
            slave_out[k + 1] = state[0]
        times = np.linspace(0.0, steps * dt, steps + 1)
        error = master_out - slave_out
        # RMS after the step transient window start (t >= 1).
        window = times >= 1.0
        fields = ["rmsError", "maxError", "finalError",
                  "delayMargin", "phaseMarginDeg", "crossoverFreq",
                  "stableByMargin", "method"]
        row = {"rmsError": num(np.sqrt(np.mean(error[window] ** 2))),
               "maxError": num(np.max(np.abs(error[window]))),
               "finalError": num(error[-1]),
               "delayMargin": num(delay_margin),
               "phaseMarginDeg": num(math.degrees(phase_margin)),
               "crossoverFreq": num(w_cross),
               "stableByMargin":
                   H["logical_scalar"](delay < delay_margin
                                       or method == "smith"),
               "method": method}
        return multi_out(it, [times.reshape(-1, 1),
                              master_out.reshape(-1, 1),
                              slave_out.reshape(-1, 1),
                              StructArray(fields, [[row]])])

    return {"teleop": (
        teleop,
        "[t, master, slave, info] = teleop(delay)\n"
        "کنترل از راه دور زیر تأخیر رفت‌وبرگشت: مسیر master با "
        "کنترلر PD روی فرمان و حالت تأخیریافته، مفصل برده را "
        "می‌راند؛ روش smith پیش‌بین اسمیت با مدل داخلی بی‌تأخیر، "
        "تأخیر را از حلقه بیرون می‌کند. گزینه‌های Kp و Kd و "
        "Trajectory پله یا سینوسی اند و info خطای RMS و حاشیهٔ "
        "تأخیر حلقه (حاشیهٔ فاز بر فرکانس گذر) را می‌دهد که فراتر "
        "از آن حلقهٔ مستقیم ناپایدار است.\n"
        "مثال: [t, m, s, info] = teleop(0.2, 'Method', 'smith')",
        (-1, 4), "رباتیک")}
