"""Phase 730: softrobot -- continuum (soft) robot kinematics.

[tip, info] = softrobot(segments) evaluates a piecewise-constant-
curvature continuum arm: segment rows are [length, curvature,
phi], bending in the plane at angle phi about the backbone (z)
axis, composed with exact arc transforms.  Options: TendonLengths
(2 per segment, antagonistic pair at TendonRadius) derives
curvature from tendon shortening instead of the curvature column;
TipForce [fx fy fz] with BendingStiffness EI per segment adds
compliant deflection by subdividing each segment into virtual
joints whose curvature follows the local bending moment, iterated
to consistency -- for a straight arm this reproduces the
cantilever tip deflection F L^3/(3EI).  info: backbone points,
tip orientation, segment curvatures used, total length.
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

    def arc_transform(length, kappa, phi):
        """Exact PCC transform: bend by kappa*length in the plane
        whose direction is phi from x, backbone initially along z."""
        theta = kappa * length
        if abs(kappa) < 1e-12:
            local = np.array([0.0, 0.0, length])
            rot_local = np.eye(3)
        else:
            # In the bending plane (u = radial, z = backbone):
            u = (1 - math.cos(theta)) / kappa
            z = math.sin(theta) / kappa
            local = np.array([u * math.cos(phi), u * math.sin(phi), z])
            # Rotation about the axis (-sin phi, cos phi, 0) by theta.
            axis = np.array([-math.sin(phi), math.cos(phi), 0.0])
            k_mat = np.array([[0, -axis[2], axis[1]],
                              [axis[2], 0, -axis[0]],
                              [-axis[1], axis[0], 0]])
            rot_local = np.eye(3) + math.sin(theta) * k_mat \
                + (1 - math.cos(theta)) * (k_mat @ k_mat)
        transform = np.eye(4)
        transform[:3, :3] = rot_local
        transform[:3, 3] = local
        return transform

    def softrobot(it, a):
        name = "softrobot"
        if len(a) < 1:
            raise EvalError(
                "softrobot قطعه‌ها را می‌خواهد: "
                "[tip, info] = softrobot([1 1.57 0])")
        segments = mat(a[0], name, "segments")
        if segments.ndim == 1:
            segments = segments.reshape(1, -1)
        if segments.shape[1] != 3 or segments.shape[0] == 0 \
                or segments.shape[0] > 100 \
                or np.any(segments[:, 0] <= 0):
            raise EvalError(
                "softrobot: segments سطرهای [طول انحنا phi] با طول "
                "مثبت است")
        n = len(segments)
        opts = opts_of(a, 1, name,
                       ["TendonLengths", "TendonRadius", "TipForce",
                        "BendingStiffness", "Samples"])
        lengths = segments[:, 0].copy()
        curvatures = segments[:, 1].copy()
        phis = segments[:, 2].copy()
        if "TendonLengths" in opts:
            tendons = mat(opts["TendonLengths"], name,
                          "TendonLengths")
            if tendons.shape != (n, 2) or np.any(tendons <= 0):
                raise EvalError(
                    "softrobot: TendonLengths ماتریس n×2 طول‌های "
                    "مثبت است")
            radius = 0.02
            if "TendonRadius" in opts:
                radius = float(H["scalar"](opts["TendonRadius"]))
                if not math.isfinite(radius) or radius <= 0:
                    raise EvalError(
                        "softrobot: TendonRadius مثبت است")
            # Antagonistic pair along +/-x at radius r: the short
            # side is the inside of the bend.  Arc lengths
            # L(1 -/+ kappa r) give kappa = (l2 - l1)/(2 r L),
            # bending toward +x (phi = 0) when l1 < l2.
            curvatures = (tendons[:, 1] - tendons[:, 0]) \
                / (2 * radius * lengths)
            phis = np.zeros(n)
        tip_force = None
        stiffness = None
        if "TipForce" in opts:
            tip_force = mat(opts["TipForce"], name,
                            "TipForce").ravel()
            if len(tip_force) != 3:
                raise EvalError(
                    "softrobot: TipForce بردار [fx fy fz] است")
            if "BendingStiffness" not in opts:
                raise EvalError(
                    "softrobot: TipForce سختی خمشی BendingStiffness "
                    "می‌خواهد")
            stiffness = mat(opts["BendingStiffness"], name,
                            "BendingStiffness").ravel()
            if len(stiffness) == 1:
                stiffness = np.full(n, stiffness[0])
            if len(stiffness) != n or np.any(stiffness <= 0):
                raise EvalError(
                    "softrobot: BendingStiffness مثبت و اسکالر یا به "
                    "شمار قطعه‌هاست")
        samples = 20
        if "Samples" in opts:
            samples = float(H["scalar"](opts["Samples"]))
            if samples != int(samples) or not 1 <= samples <= 1000:
                raise EvalError(
                    "softrobot: Samples عدد صحیح مثبت است")
            samples = int(samples)

        # Virtual-joint subdivision: each segment becomes `sub`
        # constant-curvature pieces; compliant curvature increments
        # follow the local moment M = (tip - p) x F projected on
        # the bending axis, iterated because the shape moves.
        sub = 25 if tip_force is not None else 1
        pieces = []  # (length, kappa, phi, segment index)
        for i in range(n):
            for _ in range(sub):
                pieces.append([lengths[i] / sub, curvatures[i],
                               phis[i], i])
        base_kappa = np.array([p[1] for p in pieces])

        def compose(pieces):
            transform = np.eye(4)
            points = [np.zeros(3)]
            frames = [transform.copy()]
            for length, kappa, phi, _ in pieces:
                transform = transform @ arc_transform(length, kappa,
                                                      phi)
                points.append(transform[:3, 3].copy())
                frames.append(transform.copy())
            return transform, points, frames

        transform, points, frames = compose(pieces)
        if tip_force is not None:
            for _ in range(60):
                tip = transform[:3, 3]
                new_kappa = base_kappa.copy()
                for j, (length, kappa, phi, seg) in enumerate(pieces):
                    # Bending axis in world frame at this piece.
                    axis_local = np.array(
                        [-math.sin(phi), math.cos(phi), 0.0])
                    axis_world = frames[j][:3, :3] @ axis_local
                    moment = np.cross(tip - points[j], tip_force)
                    new_kappa[j] = base_kappa[j] \
                        + float(moment @ axis_world) / stiffness[seg]
                delta = np.max(np.abs(new_kappa
                                      - np.array([p[1]
                                                  for p in pieces])))
                for j in range(len(pieces)):
                    pieces[j][1] = new_kappa[j]
                transform, points, frames = compose(pieces)
                if delta < 1e-10:
                    break
            curvatures = np.array([
                np.mean([p[1] for p in pieces if p[3] == i])
                for i in range(n)])
        # Backbone samples along the final shape.
        backbone = []
        transform_s = np.eye(4)
        per_piece = max(1, samples // max(len(pieces), 1))
        for length, kappa, phi, _ in pieces:
            for s in range(per_piece):
                frac = (s + 1) / per_piece
                step = arc_transform(length * frac, kappa, phi)
                backbone.append((transform_s @ step)[:3, 3])
            transform_s = transform_s @ arc_transform(length, kappa,
                                                      phi)
        backbone = np.array(backbone)
        tip = transform[:3, 3]
        fields = ["backbone", "orientation", "curvatures",
                  "totalLength", "tipAngle"]
        row = {"backbone": backbone,
               "orientation": transform[:3, :3],
               "curvatures": curvatures.reshape(1, -1),
               "totalLength": num(np.sum(lengths)),
               "tipAngle": num(float(np.sum(
                   [p[1] * p[0] for p in pieces])))}
        return multi_out(it, [tip.reshape(1, 3),
                              StructArray(fields, [[row]])])

    return {"softrobot": (
        softrobot,
        "[tip, info] = softrobot(segments)\n"
        "سینماتیک ربات نرم با انحنای ثابت تکه‌ای: سطرهای segments "
        "برابر [طول انحنا phi] اند و تبدیل هر قطعه کمان دقیق است. "
        "گزینهٔ TendonLengths انحنا را از کوتاهی تاندون‌های متقابل "
        "در شعاع TendonRadius می‌سازد و TipForce با "
        "BendingStiffness خمش سازگار زیر بار سر را با مفصل‌های "
        "مجازی حساب می‌کند که برای بازوی راست همان خیز تیر یکسرگیردار "
        "FL^3/(3EI) است. info نقاط ستون فقرات و جهت سر را می‌دهد.\n"
        "مثال: [tip, info] = softrobot([1 pi/2 0])",
        (-1, 2), "رباتیک")}
