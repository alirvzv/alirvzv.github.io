"""Phase 332: Voronoi cells clipped to a bounding box.

voronoi/voronoin (phase 190) expose edges and unbounded cells.
voronoiDiagram instead returns every cell as a finite polygon: the
intersection of the bounding box with the half-planes of points
closer to site i than to any other site (Sutherland-Hodgman
clipping), with exact cell areas and centroids.  The cells tile the
box, so their areas sum to the box area -- the property facility
location / market-area work actually needs.

[cells, areas, centroids, info] = voronoiDiagram(P)
[cells, areas, centroids, info] = voronoiDiagram(P, [xmin xmax ymin ymax])
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    CellArray = H["CellArray"]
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

    def clip(poly, pi, pj):
        """Keep the part of poly at least as close to pi as to pj:
        (pj-pi).x <= (|pj|^2-|pi|^2)/2."""
        if not poly:
            return poly
        d = pj - pi
        rhs = 0.5 * (float(pj @ pj) - float(pi @ pi))
        out = []
        m = len(poly)
        for k in range(m):
            cur, nxt = poly[k], poly[(k + 1) % m]
            fc = float(d @ cur) - rhs
            fn = float(d @ nxt) - rhs
            if fc <= 1e-12:
                out.append(cur)
            if (fc < -1e-12 < fn) or (fn < -1e-12 < fc):
                t = fc / (fc - fn)
                out.append(cur + t * (nxt - cur))
        return out

    def poly_area_centroid(poly):
        x = np.array([p[0] for p in poly])
        y = np.array([p[1] for p in poly])
        xn, yn = np.roll(x, -1), np.roll(y, -1)
        cross = x * yn - xn * y
        a2 = cross.sum()                      # twice signed area
        if abs(a2) < 1e-300:
            return 0.0, np.array([x.mean(), y.mean()])
        cx = ((x + xn) * cross).sum() / (3 * a2)
        cy = ((y + yn) * cross).sum() / (3 * a2)
        return abs(a2) / 2, np.array([cx, cy])

    def voronoi_diagram(it, a):
        if len(a) not in (1, 2):
            raise EvalError("voronoiDiagram یک یا دو ورودی می‌خواهد: "
                            "[cells, areas, centroids, info] = "
                            "voronoiDiagram(P, bbox)")
        P = mat("voronoiDiagram", a[0])
        if P.shape[1] != 2:
            raise EvalError("voronoiDiagram: نقاط باید دو ستون داشته باشند")
        if len(P) < 2:
            raise EvalError("voronoiDiagram: دست‌کم دو نقطه لازم است")
        if len(np.unique(P, axis=0)) < len(P):
            raise EvalError("voronoiDiagram: نقطهٔ تکراری هست؛ "
                            "تکراری‌ها را بردار")
        if len(a) == 2:
            bb = mat("voronoiDiagram", a[1]).ravel()
            if bb.size != 4:
                raise EvalError("voronoiDiagram: bbox باید "
                                "[xmin xmax ymin ymax] باشد")
            xmin, xmax, ymin, ymax = (float(v) for v in bb)
            if not (xmin < xmax and ymin < ymax):
                raise EvalError("voronoiDiagram: در bbox باید xmin<xmax و "
                                "ymin<ymax باشد")
        else:
            lo, hi = P.min(axis=0), P.max(axis=0)
            span = np.where(hi > lo, hi - lo, 1.0)
            lo, hi = lo - 0.5 * span, hi + 0.5 * span
            xmin, ymin = float(lo[0]), float(lo[1])
            xmax, ymax = float(hi[0]), float(hi[1])
        if (P[:, 0].min() < xmin or P[:, 0].max() > xmax
                or P[:, 1].min() < ymin or P[:, 1].max() > ymax):
            raise EvalError("voronoiDiagram: همهٔ نقاط باید درون bbox باشند")
        box = [np.array([xmin, ymin]), np.array([xmax, ymin]),
               np.array([xmax, ymax]), np.array([xmin, ymax])]
        cells, areas, cents = [], [], []
        for i in range(len(P)):
            poly = [p.copy() for p in box]
            for j in range(len(P)):
                if j != i:
                    poly = clip(poly, P[i], P[j])
                    if not poly:
                        break
            dedup = []
            for p in poly:
                if not dedup or np.max(np.abs(p - dedup[-1])) > 1e-12:
                    dedup.append(p)
            if len(dedup) > 1 and np.max(
                    np.abs(dedup[0] - dedup[-1])) <= 1e-12:
                dedup.pop()
            poly = dedup
            if len(poly) < 3:
                raise EvalError("voronoiDiagram: سلول تهی شد؛ bbox را "
                                "بزرگ‌تر کن")
            area, cent = poly_area_centroid(poly)
            cells.append([np.array(poly)])
            areas.append(area)
            cents.append(cent)
        # Which cells were unbounded before clipping (scipy regions)?
        from scipy.spatial import Voronoi, QhullError
        bounded = np.ones(len(P))
        try:
            vor = Voronoi(P)
            for i, region in enumerate(vor.point_region):
                if -1 in vor.regions[region] or not vor.regions[region]:
                    bounded[i] = 0.0
        except QhullError:
            bounded[:] = 0.0    # e.g. all sites collinear
        areas = np.array(areas).reshape(-1, 1)
        cents = np.array(cents)
        num = lambda x: np.array([[float(x)]])
        info = StructArray(
            ["NumSites", "BBox", "BoxArea", "TotalCellArea",
             "IsBounded", "MinArea", "MaxArea"],
            [[{"NumSites": num(len(P)),
               "BBox": np.array([[xmin, xmax, ymin, ymax]]),
               "BoxArea": num((xmax - xmin) * (ymax - ymin)),
               "TotalCellArea": num(areas.sum()),
               "IsBounded": bounded.reshape(-1, 1),
               "MinArea": num(areas.min()),
               "MaxArea": num(areas.max())}]])
        return multi_out(it, [CellArray(cells), areas, cents, info])

    cat = "هندسهٔ محاسباتی"
    return {"voronoiDiagram": (
        voronoi_diagram,
        "[cells, areas, centroids, info] = voronoiDiagram(P, bbox)\n"
        "سلول‌های ورونوی نقاط P بریده‌شده به قاب bbox=[xmin xmax ymin "
        "ymax] (پیش‌فرض: گسترهٔ نقاط با نیم‌گستره حاشیه). cells{i} "
        "چندضلعی متناهی سلول i، areas مساحت و centroids مرکز هندسی هر "
        "سلول است؛ سلول‌ها قاب را بی‌هم‌پوشانی می‌پوشانند و مجموع "
        "مساحت‌ها برابر مساحت قاب است. info.IsBounded نشان می‌دهد "
        "کدام سلول پیش از برش نیز محدود بوده است.\n"
        "مثال: [cells, areas] = voronoiDiagram([0 0; 1 0; 0 1; 1 1], [0 1 0 1])",
        (-1, 4), cat)}
