"""Phase 334: polygon point location, ear-clipping triangulation
and the smallest enclosing circle.

polyshape (phase 191) measures and combines polygons; this phase
adds the classic MATLAB inpolygon test (even-odd rule, NaN-separated
rings give holes, boundary reported separately), triangulation of a
simple (possibly concave) polygon by ear clipping with a simplicity
check, and the exact minimum enclosing circle by the incremental
boundary algorithm.

[in, on] = inpolygon(x, y, xv, yv)   |   inpolygon(Q, P)
[T, info] = triangulatePolygon(P)
[center, radius, info] = minboundcircle(P)
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def mat(name, v, allow_nan=False):
        if H["text_of"](v) is not None:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد، نه رشته")
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی ناتهی باشد")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                raise EvalError(f"{name}: مختصات باید حقیقی باشند")
            a = a.real
        a = np.asarray(a, dtype=float)
        if np.any(np.isinf(a)) or (not allow_nan and np.any(np.isnan(a))):
            raise EvalError(f"{name}: مختصات نامتناهی"
                            + ("" if allow_nan else " یا NaN")
                            + " پذیرفته نیست")
        return a

    def clean_ring(name, P):
        pts = [p for p in P]
        out = []
        for p in pts:
            if not out or np.max(np.abs(p - out[-1])) > 1e-12:
                out.append(np.array(p, dtype=float))
        if len(out) > 1 and np.max(np.abs(out[0] - out[-1])) <= 1e-12:
            out.pop()
        if len(out) < 3:
            raise EvalError(f"{name}: چندضلعی دست‌کم سه رأس متمایز می‌خواهد")
        return out

    def signed_area(pts):
        s = 0.0
        for i in range(len(pts)):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % len(pts)]
            s += x1 * y2 - x2 * y1
        return 0.5 * s

    def dist_seg(q, a, b):
        ab = b - a
        den = float(ab @ ab)
        t = 0.0 if den == 0 else max(0.0, min(1.0,
                                              float((q - a) @ ab) / den))
        return float(np.linalg.norm(q - (a + t * ab)))

    # -------------------------------------------------------- inpolygon
    def inpolygon(it, a):
        if len(a) == 4:
            x = mat("inpolygon", a[0]).ravel()
            y = mat("inpolygon", a[1]).ravel()
            xv = mat("inpolygon", a[2], allow_nan=True).ravel()
            yv = mat("inpolygon", a[3], allow_nan=True).ravel()
            if len(x) != len(y):
                raise EvalError("inpolygon: طول x و y برابر نیست")
            if len(xv) != len(yv):
                raise EvalError("inpolygon: طول xv و yv برابر نیست")
            Q = np.column_stack([x, y])
            Praw = np.column_stack([xv, yv])
        elif len(a) == 2:
            Q = mat("inpolygon", a[0])
            Praw = mat("inpolygon", a[1], allow_nan=True)
            if Q.shape[1] != 2 or Praw.shape[1] != 2:
                raise EvalError("inpolygon: Q و P باید دو ستون داشته باشند")
        else:
            raise EvalError("inpolygon دو یا چهار ورودی می‌خواهد: "
                            "[in, on] = inpolygon(x, y, xv, yv)")
        # Split polygon into rings at NaN rows (holes / islands).
        rings, cur = [], []
        for p in Praw:
            if np.isnan(p).any():
                if cur:
                    rings.append(cur)
                    cur = []
            else:
                cur.append(p)
        if cur:
            rings.append(cur)
        if not rings:
            raise EvalError("inpolygon: چندضلعی تهی است")
        rings = [clean_ring("inpolygon", r) for r in rings]
        scale = max(1.0, float(np.max(np.abs(
            np.vstack([np.array(r) for r in rings])))))
        tol = 1e-9 * scale
        inside = np.zeros(len(Q), dtype=bool)
        on = np.zeros(len(Q), dtype=bool)
        for qi, q in enumerate(Q):
            crossings = 0
            for ring in rings:
                m = len(ring)
                for i in range(m):
                    a_, b_ = ring[i], ring[(i + 1) % m]
                    if dist_seg(q, a_, b_) <= tol:
                        on[qi] = True
                    # Ray to +x, half-open in y to avoid double
                    # counting at vertices (even-odd rule).
                    if (a_[1] > q[1]) != (b_[1] > q[1]):
                        xint = a_[0] + (q[1] - a_[1]) * \
                            (b_[0] - a_[0]) / (b_[1] - a_[1])
                        if xint > q[0]:
                            crossings += 1
            inside[qi] = on[qi] or (crossings % 2 == 1)
        return multi_out(it, [inside.reshape(-1, 1), on.reshape(-1, 1)])

    # ---------------------------------------------- triangulatePolygon
    def seg_cross(p1, p2, p3, p4):
        def orient(a_, b_, c_):
            return ((b_[0] - a_[0]) * (c_[1] - a_[1])
                    - (b_[1] - a_[1]) * (c_[0] - a_[0]))
        d1, d2 = orient(p3, p4, p1), orient(p3, p4, p2)
        d3, d4 = orient(p1, p2, p3), orient(p1, p2, p4)
        return ((d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0)
                and d1 != 0 and d2 != 0 and d3 != 0 and d4 != 0)

    def triangulate_polygon(it, a):
        if len(a) != 1:
            raise EvalError("triangulatePolygon یک ورودی می‌خواهد: "
                            "[T, info] = triangulatePolygon(P)")
        P = mat("triangulatePolygon", a[0])
        if P.shape[1] != 2:
            raise EvalError("triangulatePolygon: P باید دو ستون داشته باشد")
        pts = clean_ring("triangulatePolygon", P)
        m = len(pts)
        # Simplicity: non-adjacent edges must not cross.
        for i in range(m):
            for j in range(i + 1, m):
                if i == 0 and j == m - 1 or j == i + 1:
                    continue
                if seg_cross(pts[i], pts[(i + 1) % m],
                             pts[j], pts[(j + 1) % m]):
                    raise EvalError(
                        "triangulatePolygon: چندضلعی خودمتقاطع است؛ "
                        f"یال‌های {i + 1} و {j + 1} هم را می‌برند")
        area_signed = signed_area(pts)
        if abs(area_signed) < 1e-300:
            raise EvalError("triangulatePolygon: مساحت چندضلعی صفر است")
        # Work CCW; remember original 1-based indices.
        idx = list(range(m))
        if area_signed < 0:
            idx.reverse()

        def cross3(i0, i1, i2):
            a_, b_, c_ = pts[i0], pts[i1], pts[i2]
            return ((b_[0] - a_[0]) * (c_[1] - a_[1])
                    - (b_[1] - a_[1]) * (c_[0] - a_[0]))

        def in_tri(q, i0, i1, i2):
            # Strictly inside blocks the ear; so does lying exactly
            # on the ear diagonal (i2-i0), which would split the
            # polygon through that vertex.  Lying on a polygon edge
            # of the ear does not block (collinear vertices).
            if (cross3(i0, i1, q) > 1e-12
                    and cross3(i1, i2, q) > 1e-12
                    and cross3(i2, i0, q) > 1e-12):
                return True
            return (abs(cross3(i2, i0, q)) <= 1e-12
                    and dist_seg(pts[q], pts[i2], pts[i0]) <= 1e-12
                    and np.linalg.norm(pts[q] - pts[i2]) > 1e-12
                    and np.linalg.norm(pts[q] - pts[i0]) > 1e-12)

        tris = []
        guard = 0
        while len(idx) > 3:
            guard += 1
            if guard > 100 * m * m:
                raise EvalError("triangulatePolygon: گوش‌بری پیش نرفت؛ "
                                "چندضلعی را بررسی کن")
            ear_found = False
            for k in range(len(idx)):
                i0, i1, i2 = (idx[k - 1], idx[k],
                              idx[(k + 1) % len(idx)])
                if cross3(i0, i1, i2) <= 1e-12:
                    continue            # reflex or collinear
                if any(in_tri(j, i0, i1, i2) for j in idx
                       if j not in (i0, i1, i2)):
                    continue
                tris.append((i0, i1, i2))
                idx.pop(k)
                ear_found = True
                break
            if not ear_found:
                raise EvalError("triangulatePolygon: گوشی یافت نشد؛ "
                                "چندضلعی ساده نیست یا رأس تکراری دارد")
        tris.append(tuple(idx))
        T = np.array(tris, dtype=float) + 1
        areas = np.array([abs(signed_area([pts[i] for i in t]))
                          for t in tris])
        num = lambda x: np.array([[float(x)]])
        info = StructArray(
            ["NumVertices", "NumTriangles", "PolygonArea", "TotalArea",
             "Areas"],
            [[{"NumVertices": num(m), "NumTriangles": num(len(tris)),
               "PolygonArea": num(abs(area_signed)),
               "TotalArea": num(areas.sum()),
               "Areas": areas.reshape(-1, 1)}]])
        return multi_out(it, [T, info])

    # --------------------------------------------------- minboundcircle
    def circle2(p, q):
        return (p + q) / 2, float(np.linalg.norm(p - q)) / 2

    def circle3(p, q, r):
        d = 2.0 * (p[0] * (q[1] - r[1]) + q[0] * (r[1] - p[1])
                   + r[0] * (p[1] - q[1]))
        if abs(d) < 1e-300:
            # Collinear: diameter of the farthest pair.
            pairs = [(p, q), (p, r), (q, r)]
            a_, b_ = max(pairs, key=lambda t: np.linalg.norm(t[0] - t[1]))
            return circle2(a_, b_)
        p2, q2, r2 = float(p @ p), float(q @ q), float(r @ r)
        c = np.array([(p2 * (q[1] - r[1]) + q2 * (r[1] - p[1])
                       + r2 * (p[1] - q[1])) / d,
                      (p2 * (r[0] - q[0]) + q2 * (p[0] - r[0])
                       + r2 * (q[0] - p[0])) / d])
        return c, float(np.linalg.norm(p - c))

    def minboundcircle(it, a):
        if len(a) != 1:
            raise EvalError("minboundcircle یک ورودی می‌خواهد: "
                            "[center, radius, info] = minboundcircle(P)")
        P = mat("minboundcircle", a[0])
        if P.shape[1] != 2:
            raise EvalError("minboundcircle: P باید دو ستون داشته باشد")
        if len(P) < 1:
            raise EvalError("minboundcircle: دست‌کم یک نقطه لازم است")
        # Incremental algorithm: maintain MEC of processed points;
        # when point i falls outside, it lies on the new boundary,
        # and likewise for the inner loops (Welzl's boundary rule).
        # Deterministic order; O(n^3) worst case, fine for planning
        # sizes, and exact.
        center = P[0].copy()
        radius = 0.0
        support = [0]
        for i in range(1, len(P)):
            if np.linalg.norm(P[i] - center) <= radius + 1e-12:
                continue
            center, radius = P[i].copy(), 0.0
            support = [i]
            for j in range(i):
                if np.linalg.norm(P[j] - center) <= radius + 1e-12:
                    continue
                center, radius = circle2(P[i], P[j])
                support = [i, j]
                for k in range(j):
                    if np.linalg.norm(P[k] - center) <= radius + 1e-12:
                        continue
                    center, radius = circle3(P[i], P[j], P[k])
                    support = [i, j, k]
        # Re-derive the true support: points on the boundary.
        d = np.linalg.norm(P - center, axis=1)
        on = np.where(np.abs(d - radius) <= 1e-9 * max(1.0, radius))[0]
        num = lambda x: np.array([[float(x)]])
        info = StructArray(
            ["NumPoints", "SupportIndices", "MaxDistance"],
            [[{"NumPoints": num(len(P)),
               "SupportIndices": (on.astype(float) + 1).reshape(-1, 1),
               "MaxDistance": num(d.max())}]])
        return multi_out(it, [center.reshape(1, 2), num(radius), info])

    cat = "هندسهٔ محاسباتی"
    return {
        "inpolygon": (
            inpolygon,
            "[in, on] = inpolygon(x, y, xv, yv)  یا  inpolygon(Q, P)\n"
            "آزمون درون چندضلعی با قاعدهٔ زوج‌وفرد: in درون یا روی مرز "
            "بودن هر نقطه و on روی مرز بودن آن است. حلقه‌های جداشده با "
            "NaN سوراخ می‌سازند. در فرم ماتریسی Q نقاط پرسش و P رأس‌های "
            "چندضلعی است.\n"
            "مثال: [in, on] = inpolygon(0.5, 0.5, [0 1 1 0], [0 0 1 1])",
            (-1, 2), cat),
        "triangulatePolygon": (
            triangulate_polygon,
            "[T, info] = triangulatePolygon(P)\n"
            "مثلث‌بندی چندضلعی ساده (حتی مقعر) P با گوش‌بری: T اندیس‌های "
            "1-مبنای n-2 مثلث و info مساحت چندضلعی و هر مثلث است؛ مجموع "
            "مساحت مثلث‌ها برابر مساحت چندضلعی است. چندضلعی خودمتقاطع "
            "خطاست.\n"
            "مثال: [T, info] = triangulatePolygon([0 0; 2 0; 2 2; 1 1; 0 2])",
            (-1, 2), cat),
        "minboundcircle": (
            minboundcircle,
            "[center, radius, info] = minboundcircle(P)\n"
            "کوچک‌ترین دایرهٔ دربرگیرندهٔ همهٔ نقاط P (دقیق، الگوریتم "
            "افزایشی مرز): center مرکز، radius شعاع و "
            "info.SupportIndices نقاط روی مرز دایره است که دایره را "
            "تعیین می‌کنند.\n"
            "مثال: [center, radius] = minboundcircle([0 0; 2 0; 1 1])",
            (-1, 3), cat),
    }
