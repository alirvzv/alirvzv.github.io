"""Phase 717: inversekin -- inverse kinematics by damped least squares.

[q, info] = inversekin(dh, target, q0) solves the DH chain of
kinematics (phase 716) for a Cartesian target position (1x3), with
an optional target Orientation (3x3) making the task six
dimensional.  Damped least squares with an adaptive Levenberg
damping, a step cap, optional JointLimits (nx2) enforced by
clamping, and deterministic Restarts from perturbed seeds when the
first run stalls; the best run wins.  Unreachable targets return
success=false with the residual error, never a fabricated solution.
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

    def scalar_opt(opts, key, default, name, lo=None, hi=None,
                   integer=False):
        if key not in opts:
            return default
        v = float(H["scalar"](opts[key]))
        if not math.isfinite(v) or (lo is not None and v < lo) \
                or (hi is not None and v > hi) \
                or (integer and v != int(v)):
            raise EvalError(f"{name}: {key} بیرون بازهٔ مجاز است")
        return int(v) if integer else v

    def fk(dh, q):
        frames = [np.eye(4)]
        T = np.eye(4)
        for i in range(len(q)):
            ai, alpha, d, off = dh[i]
            th = off + q[i]
            ct, st = math.cos(th), math.sin(th)
            ca, sa = math.cos(alpha), math.sin(alpha)
            T = T @ np.array([
                [ct, -st * ca, st * sa, ai * ct],
                [st, ct * ca, -ct * sa, ai * st],
                [0.0, sa, ca, d],
                [0.0, 0.0, 0.0, 1.0]])
            frames.append(T.copy())
        origins = np.array([f[:3, 3] for f in frames])
        pe = origins[-1]
        jac = np.zeros((6, len(q)))
        for i in range(len(q)):
            z = frames[i][:3, 2]
            jac[:3, i] = np.cross(z, pe - origins[i])
            jac[3:, i] = z
        return T, jac

    def inversekin(it, a):
        name = "inversekin"
        if len(a) < 3:
            raise EvalError(
                "inversekin سه ورودی می‌خواهد: "
                "[q, info] = inversekin(dh, target, q0)")
        dh = mat(a[0], name, "dh")
        if dh.ndim != 2 or dh.shape[1] != 4 or dh.shape[0] == 0 \
                or dh.shape[0] > 64:
            raise EvalError("inversekin: dh ماتریس n×4 است")
        n = dh.shape[0]
        target = mat(a[1], name, "target").ravel()
        if len(target) != 3:
            raise EvalError("inversekin: target بردار مکان سه‌تایی است")
        q0 = mat(a[2], name, "q0").ravel()
        if len(q0) != n:
            raise EvalError("inversekin: q0 به شمار مفصل‌ها درایه دارد")
        opts = opts_of(a, 3, name,
                       ["MaxIter", "Tol", "Damping", "JointLimits",
                        "Restarts", "Orientation", "Seed"])
        max_iter = scalar_opt(opts, "MaxIter", 200, name, 1, 100000,
                              integer=True)
        tol = scalar_opt(opts, "Tol", 1e-9, name, 1e-14, 1.0)
        lam0 = scalar_opt(opts, "Damping", 1e-4, name, 0.0, 10.0)
        restarts = scalar_opt(opts, "Restarts", 8, name, 0, 200,
                              integer=True)
        seed = scalar_opt(opts, "Seed", 0, name, 0, 2 ** 31 - 1,
                          integer=True)
        limits = None
        if "JointLimits" in opts:
            limits = mat(opts["JointLimits"], name, "JointLimits")
            if limits.shape != (n, 2) or np.any(limits[:, 0]
                                                 > limits[:, 1]):
                raise EvalError(
                    "inversekin: JointLimits ماتریس n×2 با کران پایین "
                    "کمتر از بالاست")
        rot_target = None
        if "Orientation" in opts:
            rot_target = mat(opts["Orientation"], name, "Orientation")
            if rot_target.shape != (3, 3):
                raise EvalError("inversekin: Orientation ماتریس 3×3 است")

        def task_error(q):
            T, jac = fk(dh, q)
            err = target - T[:3, 3]
            if rot_target is None:
                return err, jac[:3], T
            # Orientation error: 0.5 * sum cross(r_i, r_d_i).
            r, rd = T[:3, :3], rot_target
            eo = 0.5 * (np.cross(r[:, 0], rd[:, 0])
                        + np.cross(r[:, 1], rd[:, 1])
                        + np.cross(r[:, 2], rd[:, 2]))
            return np.concatenate([err, eo]), jac, T

        def solve(q_start):
            q = q_start.copy()
            if limits is not None:
                q = np.clip(q, limits[:, 0], limits[:, 1])
            lam = max(lam0, 1e-12)
            err, jac, _ = task_error(q)
            cost = float(err @ err)
            iters = 0
            for iters in range(1, max_iter + 1):
                if math.sqrt(cost) < tol:
                    break
                m = jac.shape[0]
                step = jac.T @ np.linalg.solve(
                    jac @ jac.T + (lam ** 2) * np.eye(m), err)
                step = np.clip(step, -0.5, 0.5)
                q_try = q + step
                if limits is not None:
                    q_try = np.clip(q_try, limits[:, 0], limits[:, 1])
                err_try, jac_try, _ = task_error(q_try)
                cost_try = float(err_try @ err_try)
                if cost_try < cost:
                    q, err, jac, cost = q_try, err_try, jac_try, cost_try
                    lam = max(lam * 0.5, 1e-12)
                else:
                    lam = min(lam * 4.0, 10.0)
                    if lam >= 10.0 and np.max(np.abs(step)) < 1e-12:
                        break
            return q, math.sqrt(cost), iters

        rng = np.random.default_rng(seed)
        best_q, best_err, best_iter = solve(q0)
        runs = 1
        while best_err >= tol and runs <= restarts:
            if limits is not None:
                start = rng.uniform(limits[:, 0], limits[:, 1])
            else:
                start = q0 + rng.uniform(-math.pi, math.pi, n)
            q_r, err_r, it_r = solve(start)
            runs += 1
            if err_r < best_err:
                best_q, best_err, best_iter = q_r, err_r, it_r
        T, _ = fk(dh, best_q)
        fields = ["success", "error", "iterations", "runs", "position"]
        row = {"success": H["logical_scalar"](best_err < max(tol, 1e-7)),
               "error": num(best_err), "iterations": num(best_iter),
               "runs": num(runs), "position": T[:3, 3].reshape(1, 3)}
        return multi_out(it, [best_q.reshape(1, n),
                              StructArray(fields, [[row]])])

    return {"inversekin": (
        inversekin,
        "[q, info] = inversekin(dh, target, q0)\n"
        "سینماتیک وارون بازوی DH با کمترین مربعات میراشده و میرایی "
        "تطبیقی: target مکان سه‌تایی سر بازو و q0 حدس آغازین است؛ "
        "گزینه‌های Orientation (ماتریس چرخش 3×3) کار را شش‌بعدی، "
        "JointLimits کران مفصل‌ها و Restarts آغازهای دوبارهٔ قطعی "
        "برای گریز از کمینهٔ محلی را می‌افزاید. هدف دست‌نیافتنی "
        "success نادرست و خطای باقی‌مانده می‌دهد، نه جواب ساختگی.\n"
        "مثال: [q, info] = inversekin([1 0 0 0; 1 0 0 0], "
        "[1 1 0], [0.1 0.1])",
        (-1, 2), "رباتیک")}
