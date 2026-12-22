"""Phase 190: computational geometry (delaunay, voronoi, voronoin,
convhull), backed by Qhull through scipy.spatial.

tri = delaunay(x, y) | delaunay(X)      simplices, 1-based indices
[vx, vy] = voronoi(x, y)                finite Voronoi edge endpoints
[V, C] = voronoin(X)                    vertices (first row Inf, as in
                                        MATLAB) and per-point cell lists
[k, av] = convhull(x, y) | convhull(X)  hull indices (2-D: closed
                                        polygon; 3-D: facets) and
                                        area/volume
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    CellArray = H["CellArray"]

    def mat(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد")
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی ناتهی باشد")
        if np.iscomplexobj(a):
            raise EvalError(f"{name}: نقاط باید حقیقی باشند")
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: مختصات نامتناهی پذیرفته نیست")
        return a

    def points(name, a, dims=(2,)):
        if len(a) == 2 and all(min(mat(name, v).shape) == 1 for v in a):
            x = mat(name, a[0]).ravel()
            y = mat(name, a[1]).ravel()
            if len(x) != len(y):
                raise EvalError(f"{name}: طول x و y برابر نیست")
            P = np.column_stack([x, y])
        elif len(a) == 1:
            P = mat(name, a[0])
            if P.shape[1] not in dims:
                raise EvalError(f"{name}: نقاط باید "
                                + " یا ".join(str(d) for d in dims)
                                + " ستون داشته باشند")
        else:
            raise EvalError(f"{name}: یا (x, y) بده یا ماتریس نقاط X")
        d = P.shape[1]
        if len(P) < d + 1:
            raise EvalError(f"{name}: دست‌کم {d + 1} نقطه لازم است")
        if len(np.unique(P, axis=0)) < len(P):
            raise EvalError(f"{name}: نقطهٔ تکراری هست؛ تکراری‌ها را بردار")
        return P

    def qhull(name, fn, P):
        from scipy.spatial import QhullError
        try:
            return fn(P)
        except QhullError:
            raise EvalError(f"{name}: نقاط هم‌خط/هم‌صفحه‌اند یا پیکربندی "
                            "تبهگن است؛ هندسه‌ای ساخته نمی‌شود")

    # -------------------------------------------------------- delaunay
    def delaunay(it, a):
        from scipy.spatial import Delaunay
        P = points("delaunay", a, dims=(2, 3))
        tri = qhull("delaunay", Delaunay, P)
        return tri.simplices.astype(float) + 1

    # --------------------------------------------------------- voronoi
    def voronoi(it, a):
        from scipy.spatial import Voronoi
        P = points("voronoi", a, dims=(2,))
        vor = qhull("voronoi", Voronoi, P)
        segs = [(vor.vertices[i], vor.vertices[j])
                for i, j in vor.ridge_vertices if i >= 0 and j >= 0]
        if not segs:
            empty = np.empty((2, 0))
            return multi_out(it, [empty, empty.copy()])
        vx = np.array([[s[0][0] for s in segs], [s[1][0] for s in segs]])
        vy = np.array([[s[0][1] for s in segs], [s[1][1] for s in segs]])
        return multi_out(it, [vx, vy])

    def voronoin(it, a):
        from scipy.spatial import Voronoi
        P = points("voronoin", a, dims=(2, 3))
        vor = qhull("voronoin", Voronoi, P)
        V = np.vstack([np.full((1, P.shape[1]), np.inf), vor.vertices])
        cells = []
        for region in vor.point_region:
            idx = vor.regions[region]
            # scipy marks unbounded vertices -1; MATLAB puts index 1
            # (the Inf row) in their place
            cells.append([np.array([[(i + 2) if i >= 0 else 1.0
                                      for i in idx]])])
        return multi_out(it, [V, CellArray(cells)])

    # -------------------------------------------------------- convhull
    def convhull(it, a):
        from scipy.spatial import ConvexHull
        P = points("convhull", a, dims=(2, 3))
        hull = qhull("convhull", ConvexHull, P)
        if P.shape[1] == 2:
            k = hull.vertices.astype(float) + 1
            k = np.concatenate([k, k[:1]])          # closed polygon
            return multi_out(it, [k.reshape(-1, 1),
                                  np.array([[hull.volume]])])
        return multi_out(it, [hull.simplices.astype(float) + 1,
                              np.array([[hull.volume]])])

    cat = "هندسهٔ محاسباتی"
    return {
        "delaunay": (delaunay,
                     "tri = delaunay(x, y)  |  tri = delaunay(X)\n"
                     "مثلث‌بندی دلونی نقاط؛ هر سطر tri اندیس‌های 1-مبنای "
                     "رأس‌های یک مثلث (در سه‌بعدی چهاروجهی) است.\n"
                     "مثال: tri = delaunay([0 1 0 1 0.5], [0 0 1 1 0.5])",
                     (2, 1), cat),
        "voronoi": (voronoi,
                    "[vx, vy] = voronoi(x, y)\n"
                    "یال‌های متناهی نمودار ورونوی نقاط؛ هر ستون vx و vy "
                    "دو سر یک یال است (یال‌های نامتناهی در voronoin "
                    "دیده می‌شوند).\n"
                    "مثال: [vx, vy] = voronoi([0 1 0 1 0.5], [0 0 1 1 0.5])",
                    (2, 2), cat),
        "voronoin": (voronoin,
                     "[V, C] = voronoin(X)\n"
                     "رأس‌های ورونوی V (سطر نخست Inf، نشانهٔ سلول‌های "
                     "نامحدود) و سلول C که C{i} اندیس رأس‌های سلول نقطهٔ "
                     "i است.\n"
                     "مثال: [V, C] = voronoin([0 0; 1 0; 0 1; 1 1; 0.5 0.5])",
                     (1, 2), cat),
        "convhull": (convhull,
                     "[k, av] = convhull(x, y)  |  [k, av] = convhull(X)\n"
                     "پوستهٔ محدب نقاط؛ در دوبعدی k اندیس‌های چندضلعی "
                     "بستهٔ پوسته و av مساحت آن است، در سه‌بعدی k وجه‌ها "
                     "و av حجم است.\n"
                     "مثال: [k, av] = convhull([0 1 1 0 0.5], [0 0 1 1 0.5])",
                     (2, 2), cat),
    }
