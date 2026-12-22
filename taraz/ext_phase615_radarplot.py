"""Phase 615: radarplot -- radar/spider chart geometry.

Rows of X are series, columns axes.  Values are normalised by a
per-axis maximum (data max, or explicit MaxValue scalar/vector),
placed on axes starting at the top going clockwise, and closed
into polygons whose area, perimeter and centroid are computed
exactly; concentric grid rings and axis endpoints are returned for
rendering.  Negative values are rejected unless a floor is given
via MinValue.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "گرافیک و نمودار داده‌ای"
    OPTS = ["MaxValue", "MinValue", "GridLevels"]

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"radarplot: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"radarplot: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"radarplot: {what} ماتریس ناتهی است")
        return a

    def polygon_stats(poly):
        x, y = poly[:, 0], poly[:, 1]
        cross = x[:-1] * y[1:] - x[1:] * y[:-1]
        area = 0.5 * float(cross.sum())
        per = float(np.sum(np.hypot(np.diff(x), np.diff(y))))
        if abs(area) > 1e-14:
            cx = float(np.sum((x[:-1] + x[1:]) * cross) / (6 * area))
            cy = float(np.sum((y[:-1] + y[1:]) * cross) / (6 * area))
        else:
            cx, cy = float(x.mean()), float(y.mean())
        return abs(area), per, cx, cy

    def radarplot(it, a):
        if len(a) < 1:
            raise EvalError("radarplot: [normX, info] = radarplot(X)")
        X = mat(a[0], "X")
        opts = H["name_value"]("radarplot", list(a[1:]), OPTS)
        n_series, k = X.shape
        if k < 3 or k > 100 or n_series > 1000:
            raise EvalError("radarplot: X دست‌کم سه محور و حداکثر 100 دارد")
        if not np.all(np.isfinite(X)):
            raise EvalError("radarplot: X باید سراسر متناهی باشد")
        floor = mat(opts["MinValue"], "MinValue").ravel() \
            if "MinValue" in opts else np.zeros(k)
        if floor.size == 1:
            floor = np.full(k, floor[0])
        if floor.size != k:
            raise EvalError("radarplot: MinValue اسکالر یا k عضوی است")
        if np.any(X < floor[None, :]):
            raise EvalError("radarplot: مقدار زیر MinValue است؛ کف را "
                            "پایین‌تر بگیرید")
        if "MaxValue" in opts:
            top = mat(opts["MaxValue"], "MaxValue").ravel()
            if top.size == 1:
                top = np.full(k, top[0])
            if top.size != k or np.any(top <= floor):
                raise EvalError("radarplot: MaxValue اسکالر یا k عضوی و "
                                "بزرگ‌تر از MinValue است")
        else:
            top = X.max(axis=0)
            top = np.where(top <= floor, floor + 1.0, top)
        grid_levels = int(H["scalar"](opts["GridLevels"])) \
            if "GridLevels" in opts else 4
        if grid_levels < 1 or grid_levels > 20:
            raise EvalError("radarplot: GridLevels میان 1 و 20 است")

        norm = (X - floor) / (top - floor)
        angles = np.pi / 2 - 2 * np.pi * np.arange(k) / k  # top, clockwise
        ux, uy = np.cos(angles), np.sin(angles)
        polygons = []
        rows = []
        for i in range(n_series):
            pts = np.column_stack([norm[i] * ux, norm[i] * uy])
            poly = np.vstack([pts, pts[:1]])
            polygons.append(poly)
            area, per, cx, cy = polygon_stats(poly)
            rows.append([i + 1, area, per, cx, cy, norm[i].mean(),
                         norm[i].min(), norm[i].max()])
        rings = []
        for lev in range(1, grid_levels + 1):
            r = lev / grid_levels
            pts = np.column_stack([r * ux, r * uy])
            rings.append(np.vstack([pts, pts[:1]]))
        full_area = 0.5 * k * np.sin(2 * np.pi / k)
        num = lambda v: np.array([[float(v)]])
        fields = ["polygons", "stats", "columns", "anglesDeg",
                  "axisEndpoints", "gridRings", "axisMax", "axisMin",
                  "fullArea", "areaShare"]
        stats = np.array(rows, dtype=float)
        info = H["StructArray"](fields, [[{
            "polygons": H["CellArray"]([polygons]),
            "stats": stats,
            "columns": H["CellArray"]([[
                "series", "area", "perimeter", "centroidX", "centroidY",
                "meanNorm", "minNorm", "maxNorm"]]),
            "anglesDeg": np.degrees(angles).reshape(1, -1),
            "axisEndpoints": np.column_stack([ux, uy]),
            "gridRings": H["CellArray"]([rings]),
            "axisMax": top.reshape(1, -1),
            "axisMin": floor.reshape(1, -1),
            "fullArea": num(full_area),
            "areaShare": (stats[:, 1] / full_area).reshape(-1, 1),
        }]])
        return H["multi_out"](it, [norm, info])

    return {"radarplot": (
        radarplot,
        "[normX, info] = radarplot(X, 'MaxValue', 10)\n"
        "هندسهٔ نمودار راداری: سطرهای X سری‌ها و ستون‌ها محورها؛ "
        "نرمال‌سازی با بیشینهٔ هر محور (یا MaxValue و MinValue صریح)، "
        "چندضلعی بستهٔ هر سری روی محورهای ساعت‌گرد از بالا، مساحت و "
        "محیط و مرکز ثقل دقیق، حلقه‌های شبکه و سرِ محورها در info. "
        "سهم مساحت از چندضلعی کامل هم گزارش می‌شود.\n"
        "مثال: [normX, info] = radarplot([8 6 9 5; 5 7 6 8], "
        "'MaxValue', 10)",
        (-1, 2), CAT)}
