"""Phase 729: humanoid -- biped balance by LIPM, ZMP and capture point.

[t, com, zmp, info] = humanoid(com0, vel0) simulates the linear
inverted pendulum x'' = w^2 (x - z), w = sqrt(g/h), in the sagittal
plane.  The ZMP z is placed at the capture point xi = x + v/w,
clamped to the support foot [foot - FootHalfLength, foot +
FootHalfLength]; when the capture point leaves the foot and
Stepping is on, the robot steps: the new foot lands at the capture
point (clamped by MaxStep) and balance is recovered.  Options:
Height, Gravity, FootHalfLength, MaxStep, Stepping, PushTime,
PushVelocity (impulse kick), Duration, Dt.  info: capture point
initial/final, footstep positions, step count, fell flag, minimum
ZMP margin inside the foot, natural frequency.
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

    def humanoid(it, a):
        name = "humanoid"
        if len(a) < 2:
            raise EvalError(
                "humanoid دو ورودی می‌خواهد: "
                "[t, com, zmp, info] = humanoid(com0, vel0)")
        x = float(H["scalar"](a[0]))
        v = float(H["scalar"](a[1]))
        if not (math.isfinite(x) and math.isfinite(v)):
            raise EvalError("humanoid: حالت آغازین متناهی است")
        opts = opts_of(a, 2, name,
                       ["Height", "Gravity", "FootHalfLength",
                        "MaxStep", "Stepping", "PushTime",
                        "PushVelocity", "Duration", "Dt"])
        par = {"Height": 0.8, "Gravity": 9.81,
               "FootHalfLength": 0.1, "MaxStep": 0.6,
               "PushTime": -1.0, "PushVelocity": 0.0,
               "Duration": 5.0, "Dt": 0.001}
        for key in par:
            if key in opts:
                par[key] = float(H["scalar"](opts[key]))
        if par["Height"] <= 0 or par["Gravity"] <= 0 \
                or par["FootHalfLength"] <= 0 or par["MaxStep"] <= 0 \
                or par["Duration"] <= 0 or par["Dt"] <= 0 \
                or not all(math.isfinite(val) for val in par.values()):
            raise EvalError("humanoid: پارامترها بیرون بازهٔ مجازند")
        stepping = True
        if "Stepping" in opts:
            stepping = bool(H["scalar"](opts["Stepping"]))
        dt = par["Dt"]
        steps = int(round(par["Duration"] / dt))
        if steps < 1 or steps > 2_000_000:
            raise EvalError("humanoid: شمار گام‌ها بیرون بازه است")
        omega = math.sqrt(par["Gravity"] / par["Height"])
        half = par["FootHalfLength"]
        foot = 0.0
        footsteps = [0.0]
        capture0 = x + v / omega
        com = np.zeros((steps + 1, 2))
        zmp = np.zeros(steps + 1)
        com[0] = [x, v]
        fell = False
        min_margin = half
        pushed = par["PushTime"] < 0
        step_cooldown = 0.0
        for k in range(steps):
            tk = k * dt
            if not pushed and tk >= par["PushTime"]:
                v += par["PushVelocity"]
                pushed = True
            capture = x + v / omega
            step_cooldown = max(0.0, step_cooldown - dt)
            if stepping and step_cooldown == 0.0 \
                    and abs(capture - foot) > half:
                # Step to the capture point, limited by MaxStep.
                new_foot = foot + float(np.clip(
                    capture - foot, -par["MaxStep"], par["MaxStep"]))
                if abs(new_foot - foot) > 1e-9:
                    foot = new_foot
                    footsteps.append(foot)
                    step_cooldown = 0.25  # swing time before next
            z = float(np.clip(capture, foot - half, foot + half))
            zmp[k] = z
            min_margin = min(min_margin, half - abs(z - foot))
            # Exact LIPM step with constant ZMP over dt:
            # x(t) = z + (x-z) cosh(wt) + v/w sinh(wt).
            ch, sh = math.cosh(omega * dt), math.sinh(omega * dt)
            x_new = z + (x - z) * ch + v / omega * sh
            v_new = (x - z) * omega * sh + v * ch
            x, v = x_new, v_new
            com[k + 1] = [x, v]
            if abs(x - foot) > 1.0:
                fell = True
                com[k + 2:] = com[k + 1]
                zmp[k + 1:] = z
                break
        zmp[-1] = zmp[-2] if steps else 0.0
        times = np.linspace(0.0, steps * dt, steps + 1)
        fields = ["capturePoint", "finalCapturePoint", "footsteps",
                  "stepCount", "fell", "minZmpMargin",
                  "naturalFrequency", "finalCom"]
        row = {"capturePoint": num(capture0),
               "finalCapturePoint": num(x + v / omega),
               "footsteps": np.array(footsteps).reshape(1, -1),
               "stepCount": num(len(footsteps) - 1),
               "fell": H["logical_scalar"](fell),
               "minZmpMargin": num(min_margin),
               "naturalFrequency": num(omega),
               "finalCom": np.array([[x, v]])}
        return multi_out(it, [times.reshape(-1, 1), com,
                              zmp.reshape(-1, 1),
                              StructArray(fields, [[row]])])

    return {"humanoid": (
        humanoid,
        "[t, com, zmp, info] = humanoid(com0, vel0)\n"
        "تعادل انسان‌نما با آونگ وارون خطی: شتاب مرکز جرم "
        "w^2(x-z) با w = sqrt(g/h) است و ZMP روی نقطهٔ گیرش "
        "x + v/w درون کف پا قرار می‌گیرد؛ چون نقطهٔ گیرش از پا "
        "بیرون رود ربات گام برمی‌دارد و پا روی آن می‌نشیند. "
        "گزینه‌های Height و FootHalfLength و MaxStep و Stepping و "
        "PushVelocity ضربهٔ هل‌دادن اند و info نقطهٔ گیرش، گام‌ها "
        "و افتادن را می‌دهد.\n"
        "مثال: [t, com, zmp, info] = humanoid(0, 0.35)",
        (-1, 4), "رباتیک")}
