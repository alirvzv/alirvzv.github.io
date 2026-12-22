"""Phase 725: drone -- quadrotor flight control simulation.

[t, state, info] = drone(target) flies a quadrotor from
InitialPosition to a target [x y z] (or through waypoint rows,
switching when close) under cascaded control: a position PID asks
for an acceleration, converted to desired roll/pitch and total
thrust; an attitude PD produces torques; the full rigid-body
dynamics (Euler angles, gyroscopic coupling) are integrated by
RK4.  Options: Mass, Inertia (3-vector), ArmLength, Gravity,
InitialPosition, InitialVelocity, Yaw, Duration, Dt, PositionGains
[Kp Ki Kd], AttitudeGains [Kp Kd], Wind (constant force),
MaxTilt, MaxThrust.  info: hover thrust mg, final error, peak
tilt, settling time, final per-motor thrusts from the mixing
matrix.  Hovering at the start point is an exact equilibrium.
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

    def drone(it, a):
        name = "drone"
        if len(a) < 1:
            raise EvalError(
                "drone مقصد می‌خواهد: [t, state, info] = "
                "drone([1 0 1])")
        target = mat(a[0], name, "target")
        if target.ndim == 1:
            target = target.reshape(1, -1)
        if target.shape[1] != 3 or target.shape[0] == 0 \
                or target.shape[0] > 1000:
            raise EvalError(
                "drone: target نقطهٔ [x y z] یا سطرهای نقطهٔ مسیر است")
        opts = opts_of(a, 1, name,
                       ["Mass", "Inertia", "ArmLength", "Gravity",
                        "InitialPosition", "InitialVelocity", "Yaw",
                        "Duration", "Dt", "PositionGains",
                        "AttitudeGains", "Wind", "MaxTilt",
                        "MaxThrust"])
        mass, arm, grav = 1.0, 0.25, 9.81
        duration, dt, yaw_des = 10.0, 0.002, 0.0
        max_tilt, max_thrust = 0.6, math.inf
        for key in ("Mass", "ArmLength", "Gravity", "Duration", "Dt",
                    "Yaw", "MaxTilt", "MaxThrust"):
            if key in opts:
                v = float(H["scalar"](opts[key]))
                if key == "Mass":
                    mass = v
                elif key == "ArmLength":
                    arm = v
                elif key == "Gravity":
                    grav = v
                elif key == "Duration":
                    duration = v
                elif key == "Dt":
                    dt = v
                elif key == "Yaw":
                    yaw_des = v
                elif key == "MaxTilt":
                    max_tilt = v
                else:
                    max_thrust = v
        if mass <= 0 or arm <= 0 or grav <= 0 or duration <= 0 \
                or dt <= 0 or not 0 < max_tilt < math.pi / 2 \
                or max_thrust <= 0:
            raise EvalError("drone: پارامترها بیرون بازهٔ مجازند")
        inertia = np.array([0.01, 0.01, 0.02])
        if "Inertia" in opts:
            inertia = mat(opts["Inertia"], name, "Inertia").ravel()
            if len(inertia) != 3 or np.any(inertia <= 0):
                raise EvalError("drone: Inertia بردار مثبت سه‌تایی است")
        pos0 = np.array([0.0, 0.0, 1.0])
        vel0 = np.zeros(3)
        wind = np.zeros(3)
        for key, default in (("InitialPosition", pos0),
                             ("InitialVelocity", vel0),
                             ("Wind", wind)):
            if key in opts:
                v = mat(opts[key], name, key).ravel()
                if len(v) != 3:
                    raise EvalError(f"drone: {key} بردار سه‌تایی است")
                if key == "InitialPosition":
                    pos0 = v
                elif key == "InitialVelocity":
                    vel0 = v
                else:
                    wind = v
        pos_gains = np.array([6.0, 4.0, 4.5])
        att_gains = np.array([60.0, 12.0])
        if "PositionGains" in opts:
            pos_gains = mat(opts["PositionGains"], name,
                            "PositionGains").ravel()
            if len(pos_gains) != 3 or np.any(pos_gains < 0):
                raise EvalError(
                    "drone: PositionGains بهره‌های [Kp Ki Kd] نامنفی "
                    "اند")
        if "AttitudeGains" in opts:
            att_gains = mat(opts["AttitudeGains"], name,
                            "AttitudeGains").ravel()
            if len(att_gains) != 2 or np.any(att_gains < 0):
                raise EvalError(
                    "drone: AttitudeGains بهره‌های [Kp Kd] نامنفی اند")
        steps = int(round(duration / dt))
        if steps < 1 or steps > 2_000_000:
            raise EvalError("drone: شمار گام‌ها بیرون بازه است")

        # State: pos(3) vel(3) euler(3) rates(3).
        state = np.concatenate([pos0, vel0, [0, 0, yaw_des],
                                np.zeros(3)])
        integral = np.zeros(3)
        wp_idx = 0
        history = np.zeros((steps + 1, 9))
        history[0] = np.concatenate([state[:6], state[6:9]])
        thrust_hist = np.zeros(steps + 1)
        torque_last = np.zeros(3)
        thrust_last = mass * grav

        def rotation(euler):
            phi, theta, psi = euler
            rx = np.array([[1, 0, 0],
                           [0, math.cos(phi), -math.sin(phi)],
                           [0, math.sin(phi), math.cos(phi)]])
            ry = np.array([[math.cos(theta), 0, math.sin(theta)],
                           [0, 1, 0],
                           [-math.sin(theta), 0, math.cos(theta)]])
            rz = np.array([[math.cos(psi), -math.sin(psi), 0],
                           [math.sin(psi), math.cos(psi), 0],
                           [0, 0, 1.0]])
            return rz @ ry @ rx

        def deriv(state, thrust, torque):
            rot = rotation(state[6:9])
            acc = (rot @ np.array([0, 0, thrust]) + wind) / mass \
                - np.array([0, 0, grav])
            phi, theta, _ = state[6:9]
            rates = state[9:12]
            # Euler-angle kinematics (guarded near gimbal lock).
            ct = math.cos(theta)
            ct = ct if abs(ct) > 1e-6 else math.copysign(1e-6, ct)
            euler_dot = np.array([
                rates[0] + (rates[1] * math.sin(phi)
                            + rates[2] * math.cos(phi))
                * math.tan(theta),
                rates[1] * math.cos(phi) - rates[2] * math.sin(phi),
                (rates[1] * math.sin(phi)
                 + rates[2] * math.cos(phi)) / ct])
            rates_dot = (torque - np.cross(rates, inertia * rates)) \
                / inertia
            return np.concatenate([state[3:6], acc, euler_dot,
                                   rates_dot])

        for k in range(steps):
            goal = target[wp_idx]
            if wp_idx < len(target) - 1 \
                    and np.linalg.norm(goal - state[:3]) < 0.15:
                wp_idx += 1
                goal = target[wp_idx]
            err = goal - state[:3]
            integral = np.clip(integral + err * dt, -1.5, 1.5)  # anti-windup
            acc_des = (pos_gains[0] * err + pos_gains[1] * integral
                       - pos_gains[2] * state[3:6])
            # Desired thrust vector in world frame.
            force_des = mass * (acc_des + np.array([0, 0, grav])) \
                - wind * 0  # wind is a disturbance, not fed forward
            thrust = float(np.linalg.norm(force_des))
            thrust = min(thrust, max_thrust)
            # Desired roll/pitch for the thrust direction at yaw_des.
            direction = force_des / max(np.linalg.norm(force_des),
                                        1e-12)
            psi = yaw_des
            # Body z axis must align with direction:
            # direction = Rz(psi) Ry(theta) Rx(phi) [0 0 1].
            dx = math.cos(psi) * direction[0] \
                + math.sin(psi) * direction[1]
            dy = -math.sin(psi) * direction[0] \
                + math.cos(psi) * direction[1]
            theta_des = math.asin(max(-1.0, min(1.0, dx)))
            phi_des = math.asin(max(-1.0, min(
                1.0, -dy / max(math.cos(theta_des), 1e-9))))
            phi_des = float(np.clip(phi_des, -max_tilt, max_tilt))
            theta_des = float(np.clip(theta_des, -max_tilt, max_tilt))
            att_des = np.array([phi_des, theta_des, yaw_des])
            att_err = (att_des - state[6:9] + math.pi) \
                % (2 * math.pi) - math.pi
            torque = inertia * (att_gains[0] * att_err
                                - att_gains[1] * state[9:12])
            torque_last, thrust_last = torque, thrust
            k1 = deriv(state, thrust, torque)
            k2 = deriv(state + 0.5 * dt * k1, thrust, torque)
            k3 = deriv(state + 0.5 * dt * k2, thrust, torque)
            k4 = deriv(state + dt * k3, thrust, torque)
            state = state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            history[k + 1] = np.concatenate([state[:6], state[6:9]])
            thrust_hist[k + 1] = thrust
        thrust_hist[0] = thrust_hist[1] if steps else mass * grav
        times = np.linspace(0.0, steps * dt, steps + 1)
        final_goal = target[-1]
        errors = np.linalg.norm(history[:, :3] - final_goal, axis=1)
        outside = np.flatnonzero(errors > 0.05)
        settling = float(times[outside[-1]]) if len(outside) else 0.0
        if len(outside) and outside[-1] == steps:
            settling = math.inf
        tilt = np.sqrt(history[:, 6] ** 2 + history[:, 7] ** 2)
        # X-quad mixing: motors at (+-arm, +-arm) in body frame,
        # yaw torque from drag ratio 0.02 m nominal.
        mix = np.array([
            [1, 1, 1, 1],
            [arm, -arm, -arm, arm],
            [-arm, -arm, arm, arm],
            [0.02, -0.02, 0.02, -0.02]])
        motors = np.linalg.solve(
            mix, np.concatenate([[thrust_last], torque_last]))
        fields = ["hoverThrust", "finalError", "maxTilt",
                  "settlingTime", "finalPosition", "motorThrusts",
                  "waypointsReached"]
        row = {"hoverThrust": num(mass * grav),
               "finalError": num(errors[-1]),
               "maxTilt": num(np.max(tilt)),
               "settlingTime": num(settling),
               "finalPosition": history[-1, :3].reshape(1, 3),
               "motorThrusts": motors.reshape(1, 4),
               "waypointsReached": num(wp_idx + 1)}
        return multi_out(it, [times.reshape(-1, 1), history,
                              StructArray(fields, [[row]])])

    return {"drone": (
        drone,
        "[t, state, info] = drone(target)\n"
        "شبیه‌سازی کنترل پرواز کوادروتور: PID مکان شتاب خواسته را "
        "به شیب و رانش کل و PD وضعیت گشتاورها را می‌سازد و دینامیک "
        "کامل جسم صلب با RK4 انتگرال می‌شود. target نقطهٔ [x y z] "
        "یا سطرهای نقطهٔ مسیر است؛ گزینه‌های Mass و Inertia و "
        "InitialPosition و Wind نیروی باد ثابت و MaxTilt و بهره‌ها "
        "اند. state سطرهای [مکان سرعت زاویه‌های اویلر] و info رانش "
        "شناوری mg و خطای پایانی و رانش موتورها را می‌دهد.\n"
        "مثال: [t, state, info] = drone([1 0 1])",
        (-1, 3), "رباتیک")}
