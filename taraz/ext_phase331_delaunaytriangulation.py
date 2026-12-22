"""Phase 331: Delaunay triangulation analysis.

delaunay (phase 190) returns only the simplex list.  This phase adds
the analysis layer MATLAB exposes through delaunayTriangulation:
triangle quality/area/hull information, point location with
barycentric coordinates, and circumcentres with circumradii.

[T, info] = delaunayTriangulation(P)   T: Mx3 1-based triangles (2-D)
[ti, bary] = pointLocation(P, T, Q)    containing triangle per query
[C, R] = circumcenter(P, T)            circumcentre / radius per row
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def mat(name, v):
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
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: مختصات نامتناهی یا NaN پذیرفته نیست")
        return a

    def points(name, v, cols=2):
        P = mat(name, v)
        if P.shape[1] != cols:
            raise EvalError(f"{name}: نقاط باید {cols} ستون داشته باشند")
        return P

    def triangles(name, v, npts):
        T = mat(name, v)
        if T.shape[1] != 3:
            raise EvalError(f"{name}: T باید سه ستون اندیس رأس داشته باشد")
        if np.any(T != np.round(T)) or T.min() < 1 or T.max() > npts:
            raise EvalError(f"{name}: اندیس‌های T صحیح و میان 1 و "
                            f"{npts} باشند")
        T = T.astype(int) - 1
        for row in T:
            if len(set(row.tolist())) < 3:
                raise EvalError(f"{name}: مثلث با رأس تکراری نمی‌شود")
        return T

    def tri_areas(P, T):
        a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        cross = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                 - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
        return 0.5 * cross

    def delaunay_triangulation(it, a):
        if len(a) != 1:
            raise EvalError("delaunayTriangulation یک ورودی می‌خواهد: "
                            "[T, info] = delaunayTriangulation(P)")
        P = points("delaunayTriangulation", a[0])
        if len(P) < 3:
            raise EvalError("delaunayTriangulation: دست‌کم سه نقطه لازم است")
        if len(np.unique(P, axis=0)) < len(P):
            raise EvalError("delaunayTriangulation: نقطهٔ تکراری هست؛ "
                            "تکراری‌ها را بردار")
        from scipy.spatial import Delaunay, ConvexHull, QhullError
        try:
            tri = Delaunay(P)
            hull = ConvexHull(P)
        except QhullError:
            raise EvalError("delaunayTriangulation: نقاط هم‌خط‌اند یا "
                            "پیکربندی تبهگن است") from None
        T = tri.simplices
        signed = tri_areas(P, T)
        areas = np.abs(signed)
        # Quality q = 4*sqrt(3)*area / sum(edge^2): 1 for equilateral,
        # -> 0 for a sliver.  Standard mesh-quality measure.
        quality = np.empty(len(T))
        for i, row in enumerate(T):
            q = P[row]
            e2 = sum(float(np.sum((q[j] - q[(j + 1) % 3]) ** 2))
                     for j in range(3))
            quality[i] = 4 * math.sqrt(3) * areas[i] / e2 if e2 else 0.0
        edges = set()
        for row in T:
            for j in range(3):
                u, v = int(row[j]), int(row[(j + 1) % 3])
                edges.add((min(u, v), max(u, v)))
        hull_idx = hull.vertices.astype(float) + 1
        fields = ["NumPoints", "NumTriangles", "NumEdges", "HullArea",
                  "TotalArea", "MinArea", "MaxArea", "MinQuality",
                  "MeanQuality", "HullIndices", "Areas", "Quality"]
        num = lambda x: np.array([[float(x)]])
        row = {"NumPoints": num(len(P)), "NumTriangles": num(len(T)),
               "NumEdges": num(len(edges)), "HullArea": num(hull.volume),
               "TotalArea": num(areas.sum()), "MinArea": num(areas.min()),
               "MaxArea": num(areas.max()),
               "MinQuality": num(quality.min()),
               "MeanQuality": num(quality.mean()),
               "HullIndices": hull_idx.reshape(-1, 1),
               "Areas": areas.reshape(-1, 1),
               "Quality": quality.reshape(-1, 1)}
        info = StructArray(fields, [[row]])
        return multi_out(it, [T.astype(float) + 1, info])

    def point_location(it, a):
        if len(a) != 3:
            raise EvalError("pointLocation سه ورودی می‌خواهد: "
                            "[ti, bary] = pointLocation(P, T, Q)")
        P = points("pointLocation", a[0])
        T = triangles("pointLocation", a[1], len(P))
        Q = points("pointLocation", a[2])
        signed = tri_areas(P, T)
        if np.any(np.abs(signed) < 1e-300):
            raise EvalError("pointLocation: مثلث تبهگن با مساحت صفر هست")
        ti = np.zeros(len(Q))
        bary = np.full((len(Q), 3), np.nan)
        for qi, q in enumerate(Q):
            best = None
            for t_idx, row in enumerate(T):
                A, B, C = P[row[0]], P[row[1]], P[row[2]]
                den = ((B[1] - C[1]) * (A[0] - C[0])
                       + (C[0] - B[0]) * (A[1] - C[1]))
                if den == 0:
                    continue
                l1 = ((B[1] - C[1]) * (q[0] - C[0])
                      + (C[0] - B[0]) * (q[1] - C[1])) / den
                l2 = ((C[1] - A[1]) * (q[0] - C[0])
                      + (A[0] - C[0]) * (q[1] - C[1])) / den
                l3 = 1.0 - l1 - l2
                lam = np.array([l1, l2, l3])
                if lam.min() >= -1e-12:
                    # On a shared edge two triangles qualify; the
                    # first (lowest index) wins, deterministically.
                    best = (t_idx + 1, np.clip(lam, 0.0, None))
                    break
            if best is not None:
                ti[qi] = best[0]
                s = best[1].sum()
                bary[qi] = best[1] / s if s else best[1]
            # outside: ti = 0 and bary = NaN row, as documented
        return multi_out(it, [ti.reshape(-1, 1), bary])

    def circumcenter(it, a):
        if len(a) != 2:
            raise EvalError("circumcenter دو ورودی می‌خواهد: "
                            "[C, R] = circumcenter(P, T)")
        P = points("circumcenter", a[0])
        T = triangles("circumcenter", a[1], len(P))
        C = np.empty((len(T), 2))
        R = np.empty((len(T), 1))
        for i, row in enumerate(T):
            A, B, Cc = P[row[0]], P[row[1]], P[row[2]]
            d = 2.0 * (A[0] * (B[1] - Cc[1]) + B[0] * (Cc[1] - A[1])
                       + Cc[0] * (A[1] - B[1]))
            if abs(d) < 1e-300:
                raise EvalError("circumcenter: مثلث هم‌خط مرکز محیطی ندارد")
            a2, b2, c2 = (float(A @ A), float(B @ B), float(Cc @ Cc))
            ux = (a2 * (B[1] - Cc[1]) + b2 * (Cc[1] - A[1])
                  + c2 * (A[1] - B[1])) / d
            uy = (a2 * (Cc[0] - B[0]) + b2 * (A[0] - Cc[0])
                  + c2 * (B[0] - A[0])) / d
            C[i] = (ux, uy)
            R[i, 0] = math.hypot(A[0] - ux, A[1] - uy)
        return multi_out(it, [C, R])

    cat = "هندسهٔ محاسباتی"
    return {
        "delaunayTriangulation": (
            delaunay_triangulation,
            "[T, info] = delaunayTriangulation(P)\n"
            "مثلث‌بندی دلونی نقاط دوبعدی P با تحلیل کامل: T اندیس‌های "
            "1-مبنای مثلث‌ها و info ساختاری با شمار نقطه و مثلث و یال، "
            "مساحت پوسته و مجموع مساحت مثلث‌ها، مساحت و کیفیت هر مثلث "
            "(کیفیت 1 برای متساوی‌الاضلاع و نزدیک صفر برای مثلث باریک) "
            "و اندیس‌های پوستهٔ محدب است.\n"
            "مثال: [T, info] = delaunayTriangulation([0 0; 1 0; 0 1; 1 1; 0.5 0.5])",
            (-1, 2), cat),
        "pointLocation": (
            point_location,
            "[ti, bary] = pointLocation(P, T, Q)\n"
            "برای هر نقطهٔ پرسش Q مثلث دربرگیرنده از مثلث‌بندی (P,T) را "
            "با مختصات باری‌سنتریک آن می‌یابد؛ ti اندیس 1-مبنای مثلث و "
            "bary سطر وزن‌های سه رأس است (جمعشان 1). نقطهٔ بیرون از "
            "پوسته ti=0 و سطر NaN می‌گیرد.\n"
            "مثال: [ti, bary] = pointLocation([0 0; 1 0; 0 1], [1 2 3], [0.25 0.25])",
            (-1, 2), cat),
        "circumcenter": (
            circumcenter,
            "[C, R] = circumcenter(P, T)\n"
            "مرکز و شعاع دایرهٔ محیطی هر مثلث T از نقاط P؛ هر سطر C مرکز "
            "یک مثلث و R شعاع متناظر است. برای مثلث قائم‌الزاویه مرکز "
            "وسط وتر است.\n"
            "مثال: [C, R] = circumcenter([0 0; 2 0; 0 2], [1 2 3])",
            (-1, 2), cat),
    }
