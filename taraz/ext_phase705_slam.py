"""Phase 705: EKF SLAM (slam).

Two-dimensional extended-Kalman-filter SLAM with known data
association: the state is the robot pose [x, y, theta] followed by
landmark positions, odometry rows [dx, dy, dtheta] in the body frame
drive the prediction, and observations [step, id, range, bearing]
drive the update.  A landmark seen for the first time is initialised
from the observation with its uncertainty folded into the covariance,
so pose and map errors stay correlated exactly as in the textbook
formulation.  The full trajectory and the final covariance trace are
reported.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what, cols):
        try:
            m = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"slam: {what} باید ماتریس عددی باشد") \
                from None
        if m.ndim != 2 or m.shape[1] != cols or m.shape[0] == 0 \
                or not np.all(np.isfinite(m)):
            raise EvalError(f"slam: {what} ماتریس با {cols} ستون و "
                            "مقادیر متناهی و ناتهی است")
        return m

    def wrap(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    def slam(it, a):
        if len(a) < 2 or len(a) % 2 != 0:
            raise EvalError("slam دو ورودی و گزینه‌های جفت نام-مقدار "
                            "می‌خواهد: [pose, map, info] = "
                            "slam(odom, obs, 'RangeNoise', 0.01)")
        odom = mat(a[0], "odom", 3)
        obs = mat(a[1], "obs", 4)
        steps = odom.shape[0]
        if steps > 10000 or obs.shape[0] > 100000:
            raise EvalError("slam: شمار گام‌ها یا مشاهده‌ها از سقف "
                            "پشتیبانی بزرگ‌تر است")
        opts = H["name_value"]("slam", list(a[2:]),
                               ["OdomNoise", "RangeNoise",
                                "BearingNoise", "InitPose"])

        def opt(name, default):
            v = float(H["scalar"](opts[name])) if name in opts \
                else default
            if not np.isfinite(v) or v <= 0:
                raise EvalError(f"slam: {name} مثبت است")
            return v

        q_xy = opt("OdomNoise", 0.01)
        r_rng = opt("RangeNoise", 0.01)
        r_brg = opt("BearingNoise", 0.001)
        if "InitPose" in opts:
            pose0 = mat(opts["InitPose"], "InitPose", 3).ravel()
            if pose0.size != 3:
                raise EvalError("slam: InitPose بردار [x, y, theta] "
                                "است")
        else:
            pose0 = np.zeros(3)
        if np.any(obs[:, 0] < 1) or np.any(obs[:, 0] > steps) \
                or np.any(obs[:, 0] != np.round(obs[:, 0])):
            raise EvalError("slam: ستون step مشاهده‌ها عدد صحیح میان "
                            "1 و شمار گام‌های odom است")
        if np.any(obs[:, 2] <= 0):
            raise EvalError("slam: برد مشاهده‌ها (range) مثبت است")

        by_step = {}
        for row in obs:
            by_step.setdefault(int(row[0]), []).append(row[1:4])

        mu = pose0.copy()                    # state vector
        P = np.diag([1e-9, 1e-9, 1e-9])
        index = {}                           # landmark id -> offset
        traj = [mu[:3].copy()]

        for step in range(1, steps + 1):
            dx, dy, dth = odom[step - 1]
            th = mu[2]
            c, s = math.cos(th), math.sin(th)
            # Predict pose; landmarks unchanged.
            mu[0] += c * dx - s * dy
            mu[1] += s * dx + c * dy
            mu[2] = wrap(th + dth)
            n = mu.size
            G = np.eye(n)
            G[0, 2] = -s * dx - c * dy
            G[1, 2] = c * dx - s * dy
            Q = np.zeros((n, n))
            Q[0, 0] = Q[1, 1] = q_xy
            Q[2, 2] = q_xy * 0.1
            P = G @ P @ G.T + Q
            # Updates for this step's observations.
            for lid, rng, brg in by_step.get(step, []):
                lid = float(lid)
                if lid not in index:
                    # Initialise landmark from the observation.
                    ang = mu[2] + brg
                    lx = mu[0] + rng * math.cos(ang)
                    ly = mu[1] + rng * math.sin(ang)
                    old = mu.size
                    mu = np.concatenate([mu, [lx, ly]])
                    # Jacobian of the new landmark wrt pose and noise.
                    Jx = np.zeros((2, old))
                    Jx[0, 0] = 1.0
                    Jx[0, 2] = -rng * math.sin(ang)
                    Jx[1, 1] = 1.0
                    Jx[1, 2] = rng * math.cos(ang)
                    Jr = np.array([[math.cos(ang),
                                    -rng * math.sin(ang)],
                                   [math.sin(ang),
                                    rng * math.cos(ang)]])
                    R = np.diag([r_rng, r_brg])
                    Pnew = np.zeros((old + 2, old + 2))
                    Pnew[:old, :old] = P
                    Pnew[old:, :old] = Jx @ P
                    Pnew[:old, old:] = P @ Jx.T
                    Pnew[old:, old:] = Jx @ P @ Jx.T + Jr @ R @ Jr.T
                    P = Pnew
                    index[lid] = old
                    continue
                off = index[lid]
                ddx = mu[off] - mu[0]
                ddy = mu[off + 1] - mu[1]
                q = ddx * ddx + ddy * ddy
                if q < 1e-12:
                    raise EvalError("slam: نشانه روی خود ربات افتاده "
                                    "است؛ برد صفر معنا ندارد")
                sq = math.sqrt(q)
                pred = np.array([sq, wrap(math.atan2(ddy, ddx)
                                          - mu[2])])
                innov = np.array([rng, brg]) - pred
                innov[1] = wrap(innov[1])
                Hm = np.zeros((2, mu.size))
                Hm[0, 0] = -ddx / sq
                Hm[0, 1] = -ddy / sq
                Hm[0, off] = ddx / sq
                Hm[0, off + 1] = ddy / sq
                Hm[1, 0] = ddy / q
                Hm[1, 1] = -ddx / q
                Hm[1, 2] = -1.0
                Hm[1, off] = -ddy / q
                Hm[1, off + 1] = ddx / q
                R = np.diag([r_rng, r_brg])
                S = Hm @ P @ Hm.T + R
                try:
                    K = P @ Hm.T @ np.linalg.inv(S)
                except np.linalg.LinAlgError:
                    raise EvalError("slam: ماتریس نوآوری تکین شد") \
                        from None
                mu = mu + K @ innov
                mu[2] = wrap(mu[2])
                P = (np.eye(mu.size) - K @ Hm) @ P
            traj.append(mu[:3].copy())

        ids = sorted(index)
        if len(ids) > 2000:
            raise EvalError("slam: شمار نشانه‌ها از سقف 2000 بیشتر است")
        mp = np.array([[lid, mu[index[lid]], mu[index[lid] + 1]]
                       for lid in ids], dtype=float) \
            if ids else np.zeros((0, 3))
        fields = ["trajectory", "covarianceTrace", "landmarkCount",
                  "poseCovariance"]
        row = {
            "trajectory": np.array(traj),
            "covarianceTrace": num(np.trace(P)),
            "landmarkCount": num(len(ids)),
            "poseCovariance": P[:3, :3],
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [mu[:3].reshape(1, 3), mp, info])

    return {"slam": (
        slam,
        "[pose, map, info] = slam(odom, obs, 'OdomNoise', q, "
        "'RangeNoise', r, 'BearingNoise', b, 'InitPose', p0)\n"
        "مکان‌یابی و نقشه‌سازی همزمان با فیلتر کالمن توسعه‌یافته: odom "
        "ردیف‌های [dx, dy, dtheta] در چارچوب بدنه و obs ردیف‌های "
        "[step, id, range, bearing] است؛ pose وضعیت پایانی [x, y, "
        "theta]، map ردیف‌های [id, x, y] نشانه‌ها و info مسیر کامل، "
        "رد کوواریانس و کوواریانس وضعیت را دارد. پیوند داده معلوم "
        "فرض می‌شود (id هر نشانه داده شده است).\n"
        "مثال: odom = [1 0 0; 1 0 0]; obs = [1 1 4 0; 2 1 3 0]; "
        "[pose, map] = slam(odom, obs)",
        (-1, 3), "بینایی و صوت")}
