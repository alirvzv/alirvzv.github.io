"""Phase 723: graspplan -- force-closure grasp analysis (planar).

[quality, info] = graspplan(contacts, mu) analyses a planar grasp:
contacts rows are [x y nx ny] with the inward unit normal, mu the
Coulomb friction coefficient.  Each friction cone is linearised to
its two edges; the primitive wrenches (force and torque scaled by
CharacteristicLength) span a convex hull in wrench space.  The
Ferrari-Canny epsilon quality is the distance from the origin to
the nearest hull facet, found exactly by enumerating hull facet
planes through triples of primitive wrenches; force closure holds
exactly when epsilon > 0.  With opts ExternalWrench [fx fy tau]
the minimum total normal force resisting it is solved exactly as a
small LP by vertex enumeration.  (Name: plain `grasp` is already
the GRASP knapsack heuristic of phase 399.)
"""
import itertools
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

    def graspplan(it, a):
        name = "graspplan"
        if len(a) < 2:
            raise EvalError(
                "graspplan دو ورودی می‌خواهد: "
                "[quality, info] = graspplan(contacts, mu)")
        contacts = mat(a[0], name, "contacts")
        if contacts.ndim != 2 or contacts.shape[1] != 4 \
                or contacts.shape[0] == 0 or contacts.shape[0] > 12:
            raise EvalError(
                "graspplan: contacts سطرهای [x y nx ny] است")
        mu = float(H["scalar"](a[1]))
        if not math.isfinite(mu) or mu < 0:
            raise EvalError("graspplan: mu ضریب اصطکاک نامنفی است")
        opts = opts_of(a, 2, name,
                       ["ExternalWrench", "CharacteristicLength"])
        normals = contacts[:, 2:4]
        norms = np.linalg.norm(normals, axis=1)
        if np.any(norms == 0):
            raise EvalError("graspplan: نرمال تماس ناصفر است")
        normals = normals / norms.reshape(-1, 1)
        points = contacts[:, :2]
        char_len = None
        if "CharacteristicLength" in opts:
            char_len = float(H["scalar"](opts["CharacteristicLength"]))
            if not math.isfinite(char_len) or char_len <= 0:
                raise EvalError(
                    "graspplan: CharacteristicLength مثبت است")
        if char_len is None:
            char_len = float(np.max(np.linalg.norm(points, axis=1))) \
                or 1.0

        # Primitive wrenches from the two friction-cone edges of
        # every contact; torque scaled by the characteristic length.
        wrenches = []
        edge_dirs = []       # unit force direction per edge
        edge_normal = []     # normal-force weight per unit edge force
        for i in range(len(points)):
            n_vec = normals[i]
            t_vec = np.array([-n_vec[1], n_vec[0]])
            for sign in (1.0, -1.0):
                force = n_vec + sign * mu * t_vec
                force = force / np.linalg.norm(force)
                torque = (points[i, 0] * force[1]
                          - points[i, 1] * force[0]) / char_len
                wrenches.append(np.array(
                    [force[0], force[1], torque]))
                edge_dirs.append(force)
                edge_normal.append(float(force @ n_vec))
        wrenches = np.array(wrenches)
        grasp_matrix = wrenches.T
        rank = int(np.linalg.matrix_rank(grasp_matrix, tol=1e-10))

        # Epsilon quality: nearest hull facet to the origin.  A
        # facet plane passes through three primitive wrenches with
        # every wrench on one side; force closure iff the origin is
        # strictly inside, i.e. every facet keeps it on the inner
        # side and the nearest facet is a positive distance away.
        epsilon = 0.0
        if rank == 3:
            best = math.inf
            inside = True
            for triple in itertools.combinations(
                    range(len(wrenches)), 3):
                p0, p1, p2 = (wrenches[j] for j in triple)
                normal = np.cross(p1 - p0, p2 - p0)
                norm = np.linalg.norm(normal)
                if norm < 1e-12:
                    continue
                normal = normal / norm
                offset = float(normal @ p0)
                sides = wrenches @ normal - offset
                if np.all(sides >= -1e-9) or np.all(sides <= 1e-9):
                    # Facet; signed distance of the origin inside.
                    dist = offset if np.all(sides <= 1e-9) else -offset
                    if dist <= 0:
                        inside = False
                    best = min(best, dist)
            epsilon = best if inside and math.isfinite(best) else 0.0
        force_closure = epsilon > 1e-9

        # Minimum total normal force against an external wrench:
        # LP in edge forces f >= 0, G f = -w_ext, minimise the sum
        # of normal components; optimum at a vertex (<= 3 nonzeros).
        total_normal = math.inf
        per_contact = np.full(len(points), np.nan)
        if "ExternalWrench" in opts:
            w_ext = mat(opts["ExternalWrench"], name,
                        "ExternalWrench").ravel()
            if len(w_ext) != 3:
                raise EvalError(
                    "graspplan: ExternalWrench بردار [fx fy tau] است")
            target = -w_ext.copy()
            target[2] /= char_len
            weights = np.array(edge_normal)
            best_cost = math.inf
            best_f = None
            n_edge = len(wrenches)
            for size in (1, 2, 3):
                for combo in itertools.combinations(range(n_edge),
                                                    size):
                    sub = grasp_matrix[:, list(combo)]
                    sol, *_ = np.linalg.lstsq(sub, target, rcond=None)
                    if np.any(sol < -1e-9):
                        continue
                    if np.linalg.norm(sub @ sol - target) > 1e-7:
                        continue
                    cost = float(weights[list(combo)] @ sol)
                    if cost < best_cost:
                        best_cost = cost
                        best_f = np.zeros(n_edge)
                        best_f[list(combo)] = np.maximum(sol, 0)
            if best_f is not None:
                total_normal = best_cost
                per_contact = np.array([
                    float(weights[2 * i:2 * i + 2]
                          @ best_f[2 * i:2 * i + 2])
                    for i in range(len(points))])

        fields = ["forceClosure", "epsilon", "graspMatrix", "rank",
                  "frictionAngleDeg", "characteristicLength",
                  "totalNormalForce", "normalForces"]
        row = {"forceClosure": H["logical_scalar"](force_closure),
               "epsilon": num(epsilon),
               "graspMatrix": grasp_matrix, "rank": num(rank),
               "frictionAngleDeg": num(math.degrees(math.atan(mu))),
               "characteristicLength": num(char_len),
               "totalNormalForce": num(total_normal),
               "normalForces": per_contact.reshape(1, -1)}
        return multi_out(it, [num(epsilon),
                              StructArray(fields, [[row]])])

    return {"graspplan": (
        graspplan,
        "[quality, info] = graspplan(contacts, mu)\n"
        "تحلیل گرفتن صفحه‌ای و بستن نیرو: سطرهای contacts برابر "
        "[x y nx ny] با نرمال درونی و mu ضریب اصطکاک کولمب است. "
        "کیفیت epsilon فراری-کنی فاصلهٔ مبدأ فضای آچار تا نزدیک‌ترین "
        "وجه پوستهٔ آچارهای اولیه است و بستن نیرو دقیقاً وقتی برقرار "
        "است که epsilon مثبت باشد. گزینهٔ ExternalWrench کمترین "
        "نیروی نرمال کل برای ایستادگی در برابر آچار بیرونی را با حل "
        "دقیق برنامهٔ خطی می‌دهد.\n"
        "مثال: [q, info] = graspplan([1 0 -1 0; -1 0 1 0], 0.5)",
        (-1, 2), "رباتیک")}
