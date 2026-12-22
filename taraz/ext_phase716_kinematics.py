"""Phase 716: kinematics -- forward kinematics of a serial arm.

[T, info] = kinematics(dh, q) with standard Denavit-Hartenberg rows
dh(i,:) = [a, alpha, d, thetaOffset] and revolute joint angles q
(radians).  T is the 4x4 end-effector transform; info carries every
joint origin, the 6xn geometric Jacobian (linear rows first), the
position manipulability sqrt(det(Jv*Jv')) (or sqrt(det(Jv'*Jv)) for
fewer than three joints, zero at a singularity), reach and the
rotation matrix.  opts: Base (4x4 base transform), JointType string
of 'r'/'p' per joint (prismatic q is then the displacement added to
d, and its Jacobian column is the joint axis itself).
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
            raw = rest[0].data[0][0]
            out = {}
            for k, v in raw.items():
                canon = next((c for c in allowed
                              if c.lower() == k.lower()), None)
                if canon is None:
                    raise EvalError(f"{name}: گزینهٔ ناشناخته: {k}")
                out[canon] = v
            return out
        return H["name_value"](name, rest, allowed)

    def dh_matrix(a, alpha, d, theta):
        ct, st = math.cos(theta), math.sin(theta)
        ca, sa = math.cos(alpha), math.sin(alpha)
        return np.array([
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0]])

    def kinematics(it, a):
        name = "kinematics"
        if len(a) < 2:
            raise EvalError(
                "kinematics دو ورودی می‌خواهد: "
                "[T, info] = kinematics(dh, q)")
        dh = mat(a[0], name, "dh")
        if dh.ndim != 2 or dh.shape[1] != 4 or dh.shape[0] == 0 \
                or dh.shape[0] > 64:
            raise EvalError(
                "kinematics: dh ماتریس n×4 است: [a alpha d thetaOffset]")
        n = dh.shape[0]
        q = mat(a[1], name, "q").ravel()
        if len(q) != n:
            raise EvalError("kinematics: q به شمار مفصل‌ها درایه دارد")
        opts = opts_of(a, 2, name, ["Base", "JointType"])
        base = np.eye(4)
        if "Base" in opts:
            base = mat(opts["Base"], name, "Base")
            if base.shape != (4, 4):
                raise EvalError("kinematics: Base ماتریس 4×4 است")
        jtype = ["r"] * n
        if "JointType" in opts:
            t = H["text_of"](opts["JointType"])
            if t is None or len(t.strip()) != n or \
                    any(c not in "rp" for c in t.strip().lower()):
                raise EvalError(
                    "kinematics: JointType رشته‌ای از r و p به شمار "
                    "مفصل‌هاست")
            jtype = list(t.strip().lower())

        frames = [base]
        T = base.copy()
        for i in range(n):
            ai, alpha, d, off = dh[i]
            if jtype[i] == "r":
                step = dh_matrix(ai, alpha, d, off + q[i])
            else:
                step = dh_matrix(ai, alpha, d + q[i], off)
            T = T @ step
            frames.append(T.copy())
        origins = np.array([f[:3, 3] for f in frames])
        pe = origins[-1]
        jac = np.zeros((6, n))
        for i in range(n):
            z = frames[i][:3, 2]
            if jtype[i] == "r":
                jac[:3, i] = np.cross(z, pe - origins[i])
                jac[3:, i] = z
            else:
                jac[:3, i] = z
        jv = jac[:3]
        gram = jv @ jv.T if n >= 3 else jv.T @ jv
        manipulability = math.sqrt(max(0.0, float(np.linalg.det(gram))))
        fields = ["position", "rotation", "jointPositions", "jacobian",
                  "manipulability", "reach", "nJoints"]
        row = {"position": pe.reshape(1, 3), "rotation": T[:3, :3],
               "jointPositions": origins, "jacobian": jac,
               "manipulability": num(manipulability),
               "reach": num(np.linalg.norm(pe)), "nJoints": num(n)}
        return multi_out(it, [T, StructArray(fields, [[row]])])

    return {"kinematics": (
        kinematics,
        "[T, info] = kinematics(dh, q)\n"
        "سینماتیک مستقیم بازوی سری با پارامترهای استاندارد "
        "Denavit-Hartenberg: هر سطر dh برابر [a alpha d thetaOffset] و "
        "q زاویهٔ مفصل‌ها به رادیان است. T تبدیل 4×4 سر بازو و info "
        "شامل مکان مفصل‌ها، ژاکوبین هندسی 6×n و قابلیت حرکت "
        "(manipulability) است که در تکینگی صفر می‌شود. گزینهٔ Base "
        "تبدیل پایه و JointType رشتهٔ r و p برای مفصل چرخشی و کشویی "
        "است.\n"
        "مثال: [T, info] = kinematics([1 0 0 0; 1 0 0 0], [0 pi/2])",
        (-1, 2), "رباتیک")}
