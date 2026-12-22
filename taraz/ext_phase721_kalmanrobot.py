"""Phase 721: kalmanrobot -- EKF localisation of a differential-drive robot.

[state, info] = kalmanrobot(controls, measurements) filters the
pose [x y theta] of a unicycle robot.  controls is mx2 [v omega]
applied for Dt each step (exact arc integration); measurements is
mx2 GPS positions or mx3 [x y theta], with NaN rows (or entries)
meaning no fix that step.  Options: Dt, InitialState,
InitialCovariance (3x3 or diagonal), ProcessNoise and
MeasurementNoise (scalar, diagonal vector or full matrix).
Heading innovations are angle-wrapped.  info: covariance trace
history, final covariance, innovation norms and NIS per step, so
filter consistency can be judged, not assumed.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, name, what, allow_nan=False):
        arr = H["as_array"](v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError(f"{name}: {what} ماتریس حقیقی است")
        arr = np.asarray(arr, dtype=float)
        if not allow_nan and not np.all(np.isfinite(arr)):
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

    def cov_of(value, dim, name, what):
        arr = mat(value, name, what)
        if arr.size == 1:
            cov = np.eye(dim) * float(arr.ravel()[0])
        elif arr.ravel().size == dim:
            cov = np.diag(arr.ravel())
        elif arr.shape == (dim, dim):
            cov = arr
        else:
            raise EvalError(
                f"{name}: {what} اسکالر، بردار قطر یا ماتریس "
                f"{dim}×{dim} است")
        if np.any(np.diag(cov) < 0):
            raise EvalError(f"{name}: {what} واریانس نامنفی دارد")
        return cov

    def wrap(angle):
        return (angle + math.pi) % (2 * math.pi) - math.pi

    def kalmanrobot(it, a):
        name = "kalmanrobot"
        if len(a) < 2:
            raise EvalError(
                "kalmanrobot دو ورودی می‌خواهد: "
                "[state, info] = kalmanrobot(controls, measurements)")
        controls = mat(a[0], name, "controls")
        if controls.ndim != 2 or controls.shape[1] != 2 \
                or controls.shape[0] == 0 or controls.shape[0] > 200000:
            raise EvalError(
                "kalmanrobot: controls ماتریس m×2 از [v omega] است")
        m = controls.shape[0]
        meas = mat(a[1], name, "measurements", allow_nan=True)
        if meas.ndim != 2 or meas.shape[0] != m \
                or meas.shape[1] not in (2, 3):
            raise EvalError(
                "kalmanrobot: measurements ماتریس m×2 یا m×3 است و "
                "NaN یعنی نبود اندازه‌گیری")
        opts = opts_of(a, 2, name,
                       ["Dt", "InitialState", "InitialCovariance",
                        "ProcessNoise", "MeasurementNoise"])
        dt = 1.0
        if "Dt" in opts:
            dt = float(H["scalar"](opts["Dt"]))
            if not math.isfinite(dt) or dt <= 0:
                raise EvalError("kalmanrobot: Dt مثبت است")
        state = np.zeros(3)
        if "InitialState" in opts:
            state = mat(opts["InitialState"], name,
                        "InitialState").ravel()
            if len(state) != 3:
                raise EvalError(
                    "kalmanrobot: InitialState بردار [x y theta] است")
        cov = np.eye(3) * 0.01
        if "InitialCovariance" in opts:
            cov = cov_of(opts["InitialCovariance"], 3, name,
                         "InitialCovariance")
        q_cov = np.diag([1e-4, 1e-4, 1e-5])
        if "ProcessNoise" in opts:
            q_cov = cov_of(opts["ProcessNoise"], 3, name,
                           "ProcessNoise")
        r_dim = meas.shape[1]
        r_cov = np.eye(r_dim) * 0.01
        if "MeasurementNoise" in opts:
            r_cov = cov_of(opts["MeasurementNoise"], r_dim, name,
                           "MeasurementNoise")

        history = [state.copy()]
        traces = [float(np.trace(cov))]
        innovations = np.full(m, np.nan)
        nis = np.full(m, np.nan)
        for k in range(m):
            v, om = controls[k]
            th = state[2]
            if abs(om) < 1e-12:
                state = state + np.array(
                    [v * dt * math.cos(th), v * dt * math.sin(th), 0.0])
                jac = np.array([
                    [1, 0, -v * dt * math.sin(th)],
                    [0, 1, v * dt * math.cos(th)],
                    [0, 0, 1.0]])
            else:
                th2 = th + om * dt
                state = state + np.array([
                    v / om * (math.sin(th2) - math.sin(th)),
                    -v / om * (math.cos(th2) - math.cos(th)),
                    om * dt])
                jac = np.array([
                    [1, 0, v / om * (math.cos(th2) - math.cos(th))],
                    [0, 1, v / om * (math.sin(th2) - math.sin(th))],
                    [0, 0, 1.0]])
            state[2] = wrap(state[2])
            cov = jac @ cov @ jac.T + q_cov
            z = meas[k]
            seen = np.flatnonzero(np.isfinite(z))
            if len(seen):
                h_mat = np.zeros((len(seen), 3))
                for row, col in enumerate(seen):
                    h_mat[row, col] = 1.0
                innov = z[seen] - state[seen]
                for row, col in enumerate(seen):
                    if col == 2:
                        innov[row] = wrap(innov[row])
                s_mat = h_mat @ cov @ h_mat.T \
                    + r_cov[np.ix_(seen, seen)]
                gain = np.linalg.solve(s_mat.T, (cov @ h_mat.T).T).T
                state = state + gain @ innov
                state[2] = wrap(state[2])
                ident = np.eye(3) - gain @ h_mat
                cov = ident @ cov @ ident.T \
                    + gain @ r_cov[np.ix_(seen, seen)] @ gain.T
                innovations[k] = float(np.linalg.norm(innov))
                nis[k] = float(innov @ np.linalg.solve(s_mat, innov))
            history.append(state.copy())
            traces.append(float(np.trace(cov)))

        fields = ["covarianceTrace", "finalCovariance", "innovation",
                  "nis", "finalState"]
        row = {"covarianceTrace": np.array(traces).reshape(-1, 1),
               "finalCovariance": cov,
               "innovation": innovations.reshape(-1, 1),
               "nis": nis.reshape(-1, 1),
               "finalState": state.reshape(1, 3)}
        return multi_out(it, [np.array(history),
                              StructArray(fields, [[row]])])

    return {"kalmanrobot": (
        kalmanrobot,
        "[state, info] = kalmanrobot(controls, measurements)\n"
        "مکان‌یابی ربات دیفرانسیلی با فیلتر کالمن گسترش‌یافته: حالت "
        "[x y theta]، controls سطرهای [v omega] با انتگرال دقیق کمان "
        "و measurements مکان GPS یا [x y theta] است که NaN در آن "
        "یعنی آن گام اندازه‌گیری نیست. گزینه‌های Dt و InitialState و "
        "InitialCovariance و ProcessNoise و MeasurementNoise اند و "
        "info رد کوواریانس، نوآوری و NIS هر گام را برای سنجش سازگاری "
        "فیلتر می‌دهد.\n"
        "مثال: [state, info] = kalmanrobot([1 0; 1 0], [1 0; 2 0])",
        (-1, 2), "رباتیک")}
