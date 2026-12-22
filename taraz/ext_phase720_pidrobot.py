"""Phase 720: pidrobot -- PID control of a robot joint, simulated.

[t, y, u, info] = pidrobot(Kp, Ki, Kd) closes a PID loop around a
single joint J*y'' + b*y' + g*sin(y) = u + disturbance, integrated
by RK4 with the controller sampled every Dt (zero-order hold).
Options: Inertia, Damping, Gravity (torque amplitude), Setpoint
(scalar or [time value] rows for a piecewise-constant reference),
Duration, Dt, UMax (actuator saturation), AntiWindup (conditional
integration, default on), DerivativeFilter (first-order coefficient
in [0,1), derivative on measurement), Disturbance (constant torque
from DisturbanceTime on), InitialAngle.  info: overshoot percent,
rise and 2% settling times, steady-state error, IAE, peak control
and output.  With Gravity 0, Damping 0 and P-only control the loop
is the textbook oscillator y = r(1 - cos(sqrt(Kp/J) t)).
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, name, what):
        arr = H["as_array"](v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError(f"{name}: {what} ماتریس حقیقی است")
        arr = np.asarray(arr, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"{name}: {what} متناهی است")
        return arr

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

    def pidrobot(it, a):
        name = "pidrobot"
        if len(a) < 3:
            raise EvalError(
                "pidrobot سه بهره می‌خواهد: "
                "[t, y, u, info] = pidrobot(Kp, Ki, Kd)")
        kp, ki, kd = (float(H["scalar"](a[i])) for i in range(3))
        if not all(math.isfinite(v) and v >= 0 for v in (kp, ki, kd)):
            raise EvalError("pidrobot: بهره‌ها نامنفی و متناهی‌اند")
        opts = opts_of(a, 3, name,
                       ["Inertia", "Damping", "Gravity", "Setpoint",
                        "Duration", "Dt", "UMax", "AntiWindup",
                        "DerivativeFilter", "Disturbance",
                        "DisturbanceTime", "InitialAngle"])
        par = {"Inertia": 1.0, "Damping": 0.1, "Gravity": 0.0,
               "Duration": 10.0, "Dt": 0.001, "UMax": math.inf,
               "DerivativeFilter": 0.0, "Disturbance": 0.0,
               "DisturbanceTime": 0.0, "InitialAngle": 0.0}
        for key in par:
            if key in opts:
                par[key] = float(H["scalar"](opts[key]))
        if par["Inertia"] <= 0 or par["Damping"] < 0 \
                or par["Duration"] <= 0 or par["Dt"] <= 0 \
                or par["UMax"] <= 0 \
                or not 0 <= par["DerivativeFilter"] < 1 \
                or not all(math.isfinite(par[k]) for k in
                           ("Inertia", "Damping", "Gravity",
                            "Duration", "Dt", "DerivativeFilter",
                            "Disturbance", "InitialAngle")):
            raise EvalError("pidrobot: پارامترها بیرون بازهٔ مجازند")
        anti_windup = True
        if "AntiWindup" in opts:
            anti_windup = bool(H["scalar"](opts["AntiWindup"]))
        ref_rows = np.array([[0.0, 1.0]])
        if "Setpoint" in opts:
            sp = mat(opts["Setpoint"], name, "Setpoint")
            if sp.size == 1:
                ref_rows = np.array([[0.0, float(sp.ravel()[0])]])
            elif sp.ndim == 2 and sp.shape[1] == 2 \
                    and np.all(np.diff(sp[:, 0]) > 0):
                ref_rows = sp
            else:
                raise EvalError(
                    "pidrobot: Setpoint اسکالر یا سطرهای [زمان مقدار] "
                    "با زمان افزایشی است")

        dt = par["Dt"]
        steps = int(round(par["Duration"] / dt))
        if steps < 1 or steps > 2_000_000:
            raise EvalError("pidrobot: شمار گام‌ها بیرون بازه است")
        times = np.linspace(0.0, steps * dt, steps + 1)
        y = np.zeros(steps + 1)
        u_out = np.zeros(steps + 1)
        state = np.array([par["InitialAngle"], 0.0])
        y[0] = state[0]
        integral = 0.0
        d_filt = 0.0
        prev_y = state[0]
        alpha = par["DerivativeFilter"]

        def reference(tk):
            idx = np.searchsorted(ref_rows[:, 0], tk, side="right") - 1
            return ref_rows[max(idx, 0), 1]

        def deriv(state, u, tk):
            dist = par["Disturbance"] if tk >= par["DisturbanceTime"] \
                else 0.0
            acc = (u + dist - par["Damping"] * state[1]
                   - par["Gravity"] * math.sin(state[0])) / par["Inertia"]
            return np.array([state[1], acc])

        for k in range(steps):
            tk = times[k]
            err = reference(tk) - state[0]
            d_raw = -(state[0] - prev_y) / dt if k else 0.0
            d_filt = alpha * d_filt + (1 - alpha) * d_raw
            prev_y = state[0]
            u_unsat = kp * err + ki * integral + kd * d_filt
            u = float(np.clip(u_unsat, -par["UMax"], par["UMax"]))
            # Conditional integration: do not wind up while saturated
            # in the direction of the error.
            if not (anti_windup and u != u_unsat
                    and math.copysign(1.0, err)
                    == math.copysign(1.0, u)):
                integral += err * dt
            u_out[k] = u
            k1 = deriv(state, u, tk)
            k2 = deriv(state + 0.5 * dt * k1, u, tk + 0.5 * dt)
            k3 = deriv(state + 0.5 * dt * k2, u, tk + 0.5 * dt)
            k4 = deriv(state + dt * k3, u, tk + dt)
            state = state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            y[k + 1] = state[0]
        u_out[-1] = u_out[-2] if steps else 0.0

        final_ref = reference(times[-1])
        start_ref = reference(0.0)
        span = final_ref - par["InitialAngle"]
        if span > 0:
            overshoot = max(0.0, (np.max(y) - final_ref) / span * 100)
            rise_idx = np.flatnonzero(
                y >= par["InitialAngle"] + 0.9 * span)
        elif span < 0:
            overshoot = max(0.0, (final_ref - np.min(y)) / -span * 100)
            rise_idx = np.flatnonzero(
                y <= par["InitialAngle"] + 0.9 * span)
        else:
            overshoot = 0.0
            rise_idx = np.array([0])
        rise = float(times[rise_idx[0]]) if len(rise_idx) else math.inf
        band = 0.02 * abs(span) if span else 0.02
        outside = np.flatnonzero(np.abs(y - final_ref) > band)
        settling = float(times[outside[-1]]) if len(outside) else 0.0
        if len(outside) and outside[-1] == steps:
            settling = math.inf
        refs = np.array([reference(tk) for tk in times])
        fields = ["overshootPercent", "riseTime", "settlingTime",
                  "steadyStateError", "iae", "maxControl", "maxOutput",
                  "finalValue"]
        row = {"overshootPercent": num(overshoot),
               "riseTime": num(rise), "settlingTime": num(settling),
               "steadyStateError": num(final_ref - y[-1]),
               "iae": num(np.trapz(np.abs(refs - y), times)),
               "maxControl": num(np.max(np.abs(u_out))),
               "maxOutput": num(np.max(y)),
               "finalValue": num(y[-1])}
        return multi_out(it, [times.reshape(-1, 1), y.reshape(-1, 1),
                              u_out.reshape(-1, 1),
                              StructArray(fields, [[row]])])

    return {"pidrobot": (
        pidrobot,
        "[t, y, u, info] = pidrobot(Kp, Ki, Kd)\n"
        "شبیه‌سازی کنترل PID یک مفصل ربات با دینامیک اینرسی و میرایی "
        "و گشتاور گرانش g*sin(y) و انتگرال‌گیری RK4: گزینه‌های "
        "Inertia و Damping و Gravity و Setpoint (اسکالر یا سطرهای "
        "[زمان مقدار]) و UMax اشباع عملگر و AntiWindup ضد انباشت "
        "انتگرال و DerivativeFilter و Disturbance اغتشاش پله‌ای "
        "اند. info فراجهش، زمان صعود و نشست، خطای ماندگار و IAE را "
        "می‌دهد.\n"
        "مثال: [t, y, u, info] = pidrobot(20, 5, 2, 'Gravity', 3)",
        (-1, 4), "رباتیک")}
