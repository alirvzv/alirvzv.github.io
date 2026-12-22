"""Phase 722: slamrobot -- EKF-SLAM with known data association.

[pose, landmarks, info] = slamrobot(controls, observations) runs
simultaneous localisation and mapping for a unicycle robot: the
state is the pose [x y theta] followed by every landmark position,
so pose and map correlations are kept in one covariance.
controls is mx2 [v omega] per Dt step; observations rows are
[step, landmarkId, range, bearing] with 1-based step and id, taken
after that step's motion.  A landmark is initialised from its
first observation with the proper Jacobian; later sightings update
pose and map together.  Unseen landmarks return NaN rows.
Options: Dt, InitialPose, ProcessNoise, MeasurementNoise
[rangeVar bearingVar], InitialCovariance (pose).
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

    def wrap(angle):
        return (angle + math.pi) % (2 * math.pi) - math.pi

    def slamrobot(it, a):
        name = "slamrobot"
        if len(a) < 2:
            raise EvalError(
                "slamrobot دو ورودی می‌خواهد: "
                "[pose, landmarks] = slamrobot(controls, observations)")
        controls = mat(a[0], name, "controls")
        if controls.ndim != 2 or controls.shape[1] != 2 \
                or controls.shape[0] == 0 or controls.shape[0] > 20000:
            raise EvalError(
                "slamrobot: controls ماتریس m×2 از [v omega] است")
        m = controls.shape[0]
        obs = mat(a[1], name, "observations")
        if obs.size == 0:
            obs = np.zeros((0, 4))
        if obs.ndim != 2 or obs.shape[1] != 4 or obs.shape[0] > 200000:
            raise EvalError(
                "slamrobot: observations سطرهای "
                "[گام شناسه برد سمت] است")
        if len(obs):
            if np.any(obs[:, 0] != np.round(obs[:, 0])) \
                    or np.any(obs[:, 0] < 1) or np.any(obs[:, 0] > m) \
                    or np.any(obs[:, 1] != np.round(obs[:, 1])) \
                    or np.any(obs[:, 1] < 1) or np.any(obs[:, 1] > 500) \
                    or np.any(obs[:, 2] <= 0):
                raise EvalError(
                    "slamrobot: گام و شناسه صحیح و در بازه و برد مثبت "
                    "است")
        opts = opts_of(a, 2, name,
                       ["Dt", "InitialPose", "ProcessNoise",
                        "MeasurementNoise", "InitialCovariance"])
        dt = 1.0
        if "Dt" in opts:
            dt = float(H["scalar"](opts["Dt"]))
            if not math.isfinite(dt) or dt <= 0:
                raise EvalError("slamrobot: Dt مثبت است")
        pose = np.zeros(3)
        if "InitialPose" in opts:
            pose = mat(opts["InitialPose"], name, "InitialPose").ravel()
            if len(pose) != 3:
                raise EvalError(
                    "slamrobot: InitialPose بردار [x y theta] است")
        q_noise = np.diag([1e-4, 1e-4, 1e-5])
        if "ProcessNoise" in opts:
            v = mat(opts["ProcessNoise"], name, "ProcessNoise").ravel()
            if len(v) == 1:
                q_noise = np.eye(3) * v[0]
            elif len(v) == 3:
                q_noise = np.diag(v)
            else:
                raise EvalError(
                    "slamrobot: ProcessNoise اسکالر یا سه‌تایی است")
            if np.any(np.diag(q_noise) < 0):
                raise EvalError("slamrobot: واریانس‌ها نامنفی‌اند")
        r_noise = np.diag([0.01, 0.001])
        if "MeasurementNoise" in opts:
            v = mat(opts["MeasurementNoise"], name,
                    "MeasurementNoise").ravel()
            if len(v) == 1:
                r_noise = np.eye(2) * v[0]
            elif len(v) == 2:
                r_noise = np.diag(v)
            else:
                raise EvalError(
                    "slamrobot: MeasurementNoise [واریانس برد، سمت] "
                    "است")
            if np.any(np.diag(r_noise) <= 0):
                raise EvalError("slamrobot: واریانس اندازه‌گیری مثبت است")
        pose_cov = np.eye(3) * 1e-6
        if "InitialCovariance" in opts:
            v = mat(opts["InitialCovariance"], name,
                    "InitialCovariance").ravel()
            if len(v) == 1:
                pose_cov = np.eye(3) * v[0]
            elif len(v) == 3:
                pose_cov = np.diag(v)
            else:
                raise EvalError(
                    "slamrobot: InitialCovariance اسکالر یا سه‌تایی "
                    "است")

        max_id = int(np.max(obs[:, 1])) if len(obs) else 0
        # Full state grows as landmarks appear; slots preallocated by
        # id, inactive rows excluded from the covariance via `active`.
        state = np.concatenate([pose, np.full(2 * max_id, np.nan)])
        cov = np.zeros((3 + 2 * max_id, 3 + 2 * max_id))
        cov[:3, :3] = pose_cov
        active = [False] * max_id
        by_step = {}
        for row in obs:
            by_step.setdefault(int(row[0]), []).append(row)
        history = [pose.copy()]
        traces = [float(np.trace(pose_cov))]
        innovations = []

        for k in range(1, m + 1):
            v, om = controls[k - 1]
            th = state[2]
            if abs(om) < 1e-12:
                delta = np.array([v * dt * math.cos(th),
                                  v * dt * math.sin(th), 0.0])
                jac = np.array([
                    [1, 0, -v * dt * math.sin(th)],
                    [0, 1, v * dt * math.cos(th)],
                    [0, 0, 1.0]])
            else:
                th2 = th + om * dt
                delta = np.array([
                    v / om * (math.sin(th2) - math.sin(th)),
                    -v / om * (math.cos(th2) - math.cos(th)),
                    om * dt])
                jac = np.array([
                    [1, 0, v / om * (math.cos(th2) - math.cos(th))],
                    [0, 1, v / om * (math.sin(th2) - math.sin(th))],
                    [0, 0, 1.0]])
            state[:3] = state[:3] + delta
            state[2] = wrap(state[2])
            full_jac = np.eye(len(state))
            full_jac[:3, :3] = jac
            cov = full_jac @ cov @ full_jac.T
            cov[:3, :3] += q_noise
            for row in by_step.get(k, []):
                lid = int(row[1]) - 1
                rng_meas, brg_meas = row[2], row[3]
                slot = 3 + 2 * lid
                if not active[lid]:
                    ang = state[2] + brg_meas
                    state[slot] = state[0] + rng_meas * math.cos(ang)
                    state[slot + 1] = state[1] \
                        + rng_meas * math.sin(ang)
                    # Jacobian of the new landmark wrt pose and
                    # measurement, to seed its covariance block.
                    g_pose = np.array([
                        [1, 0, -rng_meas * math.sin(ang)],
                        [0, 1, rng_meas * math.cos(ang)]])
                    g_meas = np.array([
                        [math.cos(ang), -rng_meas * math.sin(ang)],
                        [math.sin(ang), rng_meas * math.cos(ang)]])
                    cov[slot:slot + 2, :] = g_pose @ cov[:3, :]
                    cov[:, slot:slot + 2] = cov[slot:slot + 2, :].T
                    cov[slot:slot + 2, slot:slot + 2] = (
                        g_pose @ cov[:3, :3] @ g_pose.T
                        + g_meas @ r_noise @ g_meas.T)
                    active[lid] = True
                    continue
                dx = state[slot] - state[0]
                dy = state[slot + 1] - state[1]
                dist2 = dx * dx + dy * dy
                dist = math.sqrt(max(dist2, 1e-12))
                predicted = np.array(
                    [dist, wrap(math.atan2(dy, dx) - state[2])])
                innov = np.array([rng_meas - predicted[0],
                                  wrap(brg_meas - predicted[1])])
                h_mat = np.zeros((2, len(state)))
                h_mat[0, 0], h_mat[0, 1] = -dx / dist, -dy / dist
                h_mat[0, slot], h_mat[0, slot + 1] = dx / dist, dy / dist
                h_mat[1, 0], h_mat[1, 1] = dy / dist2, -dx / dist2
                h_mat[1, 2] = -1.0
                h_mat[1, slot] = -dy / dist2
                h_mat[1, slot + 1] = dx / dist2
                s_mat = h_mat @ cov @ h_mat.T + r_noise
                gain = np.linalg.solve(s_mat.T, (cov @ h_mat.T).T).T
                # Only active entries move; inactive slots stay NaN.
                update = gain @ innov
                mask = np.zeros(len(state), dtype=bool)
                mask[:3] = True
                for j, on in enumerate(active):
                    if on:
                        mask[3 + 2 * j:5 + 2 * j] = True
                state[mask] += update[mask]
                state[2] = wrap(state[2])
                ident = np.eye(len(state)) - gain @ h_mat
                cov = ident @ cov @ ident.T \
                    + gain @ r_noise @ gain.T
                innovations.append(float(np.linalg.norm(innov)))
            history.append(state[:3].copy())
            traces.append(float(np.trace(cov[:3, :3])))

        landmarks = np.full((max_id, 2), np.nan)
        lm_cov_trace = np.full(max_id, np.nan)
        for j, on in enumerate(active):
            if on:
                landmarks[j] = state[3 + 2 * j:5 + 2 * j]
                lm_cov_trace[j] = float(
                    np.trace(cov[3 + 2 * j:5 + 2 * j,
                                 3 + 2 * j:5 + 2 * j]))
        fields = ["landmarkCount", "poseCovarianceTrace",
                  "landmarkCovarianceTrace", "innovation",
                  "finalPose"]
        row = {"landmarkCount": num(sum(active)),
               "poseCovarianceTrace": np.array(traces).reshape(-1, 1),
               "landmarkCovarianceTrace": lm_cov_trace.reshape(-1, 1),
               "innovation": np.array(innovations).reshape(-1, 1)
               if innovations else np.zeros((0, 1)),
               "finalPose": state[:3].reshape(1, 3)}
        return multi_out(it, [np.array(history), landmarks,
                              StructArray(fields, [[row]])])

    return {"slamrobot": (
        slamrobot,
        "[pose, landmarks, info] = slamrobot(controls, observations)\n"
        "اسلم EKF با تناظر معلوم: حالت یکپارچهٔ وضعیت [x y theta] و "
        "مکان همهٔ نشانه‌ها با کوواریانس مشترک است؛ controls سطرهای "
        "[v omega] و observations سطرهای [گام شناسه برد سمت] با "
        "اندیس از ۱ اند. نشانه در نخستین دید با ژاکوبین درست ساخته "
        "و در دیدهای بعدی وضعیت و نقشه با هم به‌روز می‌شوند؛ نشانهٔ "
        "نادیده NaN می‌ماند. گزینه‌های Dt و InitialPose و "
        "ProcessNoise و MeasurementNoise اند.\n"
        "مثال: [pose, lm] = slamrobot([0 0; 0 0], "
        "[1 1 5 0.9273; 2 1 5 0.9273])",
        (-1, 3), "رباتیک")}
