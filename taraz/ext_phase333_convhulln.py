"""Phase 333: N-dimensional convex hull (convhulln) and hull
membership (inconvexhull).

convhull (phase 190) covers 2-D/3-D outlines.  convhulln is the
MATLAB N-D form: facets are (d)-vertex simplices in R^d, the second
output is the d-volume (area in 2-D, volume in 3-D, hypervolume in
4-D), and info carries the (d-1)-measure of the boundary (perimeter
/ surface area / ...), the hull vertices and the exact centroid of
the hull polytope, computed by signed simplex fan decomposition
from an interior reference point.

[K, vol, info] = convhulln(P)
[in, on] = inconvexhull(P, Q)     Q rows tested against hull of P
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

    def hull_of(name, P):
        d = P.shape[1]
        if d < 2:
            raise EvalError(f"{name}: نقاط دست‌کم دو ستون می‌خواهند")
        if len(P) < d + 1:
            raise EvalError(f"{name}: در {d} بعد دست‌کم {d + 1} نقطه "
                            "لازم است")
        if len(np.unique(P, axis=0)) < len(P):
            raise EvalError(f"{name}: نقطهٔ تکراری هست؛ تکراری‌ها را بردار")
        from scipy.spatial import ConvexHull, QhullError
        try:
            return ConvexHull(P)
        except QhullError:
            raise EvalError(f"{name}: نقاط در زیرفضای کم‌بعدترند یا "
                            "پیکربندی تبهگن است") from None

    def convhulln(it, a):
        if len(a) != 1:
            raise EvalError("convhulln یک ورودی می‌خواهد: "
                            "[K, vol, info] = convhulln(P)")
        P = mat("convhulln", a[0])
        hull = hull_of("convhulln", P)
        d = P.shape[1]
        K = hull.simplices
        # Centroid by fan decomposition: simplices (ref, facet
        # vertices), ref = mean of hull vertices (strictly interior
        # unless the hull is degenerate, already excluded), tile the
        # polytope.  Qhull does not orient every facet simplex
        # consistently (a square face triangulated either way), so
        # each fan volume enters as its absolute value.
        ref = P[hull.vertices].mean(axis=0)
        fact = math.factorial(d)
        total = 0.0
        moment = np.zeros(d)
        for facet in K:
            verts = P[facet]
            det = np.linalg.det(verts - ref)
            vol_s = abs(det) / fact
            total += vol_s
            moment += vol_s * (verts.sum(axis=0) + ref) / (d + 1)
        centroid = moment / total if total != 0 else ref
        num = lambda x: np.array([[float(x)]])
        info = StructArray(
            ["Dimension", "NumPoints", "NumVertices", "NumFacets",
             "Volume", "SurfaceMeasure", "Vertices", "Centroid"],
            [[{"Dimension": num(d), "NumPoints": num(len(P)),
               "NumVertices": num(len(hull.vertices)),
               "NumFacets": num(len(K)), "Volume": num(hull.volume),
               "SurfaceMeasure": num(hull.area),
               "Vertices": (hull.vertices.astype(float) + 1).reshape(-1, 1),
               "Centroid": centroid.reshape(1, -1)}]])
        return multi_out(it, [K.astype(float) + 1,
                              num(hull.volume), info])

    def inconvexhull(it, a):
        if len(a) != 2:
            raise EvalError("inconvexhull دو ورودی می‌خواهد: "
                            "[in, on] = inconvexhull(P, Q)")
        P = mat("inconvexhull", a[0])
        Q = mat("inconvexhull", a[1])
        if Q.shape[1] != P.shape[1]:
            raise EvalError("inconvexhull: Q باید همان شمار ستون P را "
                            "داشته باشد")
        hull = hull_of("inconvexhull", P)
        # hull.equations rows [normal, offset], outward normal:
        # inside iff normal.q + offset <= 0 for every facet.
        vals = Q @ hull.equations[:, :-1].T + hull.equations[:, -1]
        scale = max(1.0, float(np.max(np.abs(P))))
        tol = 1e-9 * scale
        worst = vals.max(axis=1)
        on = np.abs(worst) <= tol
        inside = worst <= tol
        return multi_out(it, [inside.reshape(-1, 1).astype(bool),
                              on.reshape(-1, 1).astype(bool)])

    cat = "هندسهٔ محاسباتی"
    return {
        "convhulln": (
            convhulln,
            "[K, vol, info] = convhulln(P)\n"
            "پوستهٔ محدب Nبعدی نقاط P: K وجه‌ها (هر سطر d اندیس 1-مبنا "
            "در R^d)، vol حجم dبعدی (مساحت در دوبعدی و حجم در سه‌بعدی و "
            "ابرحجم در چهاربعدی) و info ساختاری با اندازهٔ مرز (محیط یا "
            "مساحت سطح)، رأس‌های پوسته و مرکز هندسی دقیق چندوجهی پوسته "
            "است.\n"
            "مثال: [K, vol] = convhulln([0 0 0; 2 0 0; 0 2 0; 0 0 2])",
            (-1, 3), cat),
        "inconvexhull": (
            inconvexhull,
            "[in, on] = inconvexhull(P, Q)\n"
            "برای هر سطر Q می‌گوید درون پوستهٔ محدب نقاط P هست یا نه "
            "(in) و روی مرز پوسته هست یا نه (on)؛ در هر بعد، با "
            "نیم‌فضاهای وجه‌های پوسته.\n"
            "مثال: [in, on] = inconvexhull([0 0; 2 0; 0 2], [0.5 0.5; 2 2])",
            (-1, 2), cat),
    }
