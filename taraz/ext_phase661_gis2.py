"""Phase 661: gispoints -- point-pattern GIS analysis.

Local tangent-plane projection (km) of lat/lon points, then the
classic point-pattern summaries: mean centre, standard distance,
mean nearest-neighbour distance, Clark-Evans index against complete
spatial randomness (area from the convex hull), convex-hull area and
perimeter, and -- when values are supplied -- Moran's I spatial
autocorrelation with inverse-distance weights plus an IDW
(inverse-distance-weighted) interpolation grid over the bounding box.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "زمان و مکان"
    OPTS = ["Values", "Grid", "Power", "AreaKm2"]
    R_EARTH = 6371.0088

    def vec(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"gispoints: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"gispoints: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float).ravel()
        if a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"gispoints: {what} بردار متناهی ناتهی است")
        return a

    def hull(pts):
        # Monotone chain; pts sorted unique (x, y) tuples.
        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) \
                - (a[1] - o[1]) * (b[0] - o[0])
        lower = []
        for p in pts:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
                lower.pop()
            lower.append(p)
        upper = []
        for p in reversed(pts):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
                upper.pop()
            upper.append(p)
        return lower[:-1] + upper[:-1]

    def gispoints(it, a):
        if len(a) < 2:
            raise EvalError("gispoints: [info, Z, gx, gy] = "
                            "gispoints(lat, lon, 'Values', v)")
        lat = vec(a[0], "lat")
        lon = vec(a[1], "lon")
        if lat.size != lon.size:
            raise EvalError("gispoints: lat و lon هم‌طول‌اند")
        n = lat.size
        if n < 3:
            raise EvalError("gispoints: دست‌کم ۳ نقطه لازم است")
        if n > 2000:
            raise EvalError("gispoints: حداکثر ۲۰۰۰ نقطه")
        if np.any((lat < -90) | (lat > 90)):
            raise EvalError("gispoints: عرض جغرافیایی میان ‎-90‎ و 90 است")
        if np.any((lon < -180) | (lon > 180)):
            raise EvalError("gispoints: طول جغرافیایی میان ‎-180‎ و 180 است")
        opts = H["name_value"]("gispoints", list(a[2:]), OPTS)
        values = None
        if "Values" in opts:
            values = vec(opts["Values"], "Values")
            if values.size != n:
                raise EvalError("gispoints: Values هم‌طول نقاط است")
        power = float(H["scalar"](opts["Power"])) \
            if "Power" in opts else 2.0
        if not 0 < power <= 10:
            raise EvalError("gispoints: Power میان صفر و 10 است")
        grid = vec(opts["Grid"], "Grid") if "Grid" in opts \
            else np.array([25.0, 25.0])
        if grid.size != 2 or np.any(grid != np.round(grid)) \
                or np.any(grid < 2) or np.any(grid > 200):
            raise EvalError("gispoints: Grid دو عدد صحیح میان 2 و 200 "
                            "است: [nx ny]")
        nx, ny = int(grid[0]), int(grid[1])

        lat0, lon0 = float(lat.mean()), float(lon.mean())
        x = np.radians(lon - lon0) * R_EARTH * math.cos(math.radians(lat0))
        y = np.radians(lat - lat0) * R_EARTH
        cx, cy = float(x.mean()), float(y.mean())
        std_dist = float(np.sqrt(np.mean((x - cx) ** 2 + (y - cy) ** 2)))

        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        dist = np.hypot(dx, dy)
        np.fill_diagonal(dist, np.inf)
        nn = dist.min(axis=1)
        mean_nn = float(nn.mean())

        uniq = sorted(set(zip(x.tolist(), y.tolist())))
        h = hull(uniq) if len(uniq) >= 3 else uniq
        if len(h) >= 3:
            hx = np.array([p[0] for p in h])
            hy = np.array([p[1] for p in h])
            hull_area = 0.5 * abs(float(np.sum(
                hx * np.roll(hy, -1) - np.roll(hx, -1) * hy)))
            hull_per = float(np.sum(np.hypot(
                np.roll(hx, -1) - hx, np.roll(hy, -1) - hy)))
        else:
            hull_area, hull_per = 0.0, 0.0
        bbox_area = float((x.max() - x.min()) * (y.max() - y.min()))
        area_ref = hull_area if hull_area > 0 else bbox_area
        if "AreaKm2" in opts:
            area_ref = float(H["scalar"](opts["AreaKm2"]))
            if area_ref <= 0:
                raise EvalError("gispoints: AreaKm2 مثبت است")
        expected_nn = 0.5 * math.sqrt(area_ref / n) if area_ref > 0 else 0.0
        clark_evans = mean_nn / expected_nn if expected_nn > 0 else float("nan")

        morans_i = float("nan")
        morans_expected = -1.0 / (n - 1)
        if values is not None and np.ptp(values) > 0:
            with np.errstate(divide="ignore"):
                w = np.where(np.isfinite(dist) & (dist > 0),
                             1.0 / np.where(dist > 0, dist, 1.0), 0.0)
            z = values - values.mean()
            s0 = w.sum()
            if s0 > 0:
                morans_i = float((n / s0) * (w * np.outer(z, z)).sum()
                                 / (z @ z))

        gx = np.linspace(x.min(), x.max(), nx)
        gy = np.linspace(y.min(), y.max(), ny)
        if values is None:
            Z = np.full((ny, nx), np.nan)
        else:
            GX, GY = np.meshgrid(gx, gy)
            d2 = (GX[:, :, None] - x[None, None, :]) ** 2 \
                + (GY[:, :, None] - y[None, None, :]) ** 2
            exact = d2 == 0
            with np.errstate(divide="ignore"):
                wgt = np.where(exact, 0.0, d2 ** (-power / 2.0))
            Z = (wgt @ values) / np.maximum(wgt.sum(axis=2), 1e-300)
            hit = exact.any(axis=2)
            if np.any(hit):
                idx = np.argmax(exact, axis=2)
                Z = np.where(hit, values[idx], Z)

        def num(v):
            return np.array([[float(v)]])

        fields = ["n", "meanLat", "meanLon", "standardDistanceKm",
                  "meanNearestKm", "expectedNearestKm", "clarkEvansR",
                  "hullAreaKm2", "hullPerimeterKm", "bboxAreaKm2",
                  "moransI", "moransExpected", "nearestKm", "hullXY",
                  "areaUsedKm2"]
        row = {
            "n": num(n),
            "meanLat": num(lat0),
            "meanLon": num(lon0),
            "standardDistanceKm": num(std_dist),
            "meanNearestKm": num(mean_nn),
            "expectedNearestKm": num(expected_nn),
            "clarkEvansR": num(clark_evans),
            "hullAreaKm2": num(hull_area),
            "hullPerimeterKm": num(hull_per),
            "bboxAreaKm2": num(bbox_area),
            "moransI": num(morans_i),
            "moransExpected": num(morans_expected),
            "nearestKm": nn.reshape(-1, 1),
            "hullXY": np.array(h, dtype=float).reshape(-1, 2)
            if h else np.zeros((0, 2)),
            "areaUsedKm2": num(area_ref),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [info, Z, gx.reshape(1, -1),
                                   gy.reshape(1, -1)])

    return {"gispoints": (
        gispoints,
        "[info, Z, gx, gy] = gispoints(lat, lon, 'Values', v, "
        "'Grid', [nx ny], 'Power', 2)\n"
        "تحلیل الگوی نقاط جغرافیایی (سامانهٔ اطلاعات جغرافیایی): مرکز "
        "میانگین، فاصلهٔ استاندارد، میانگین فاصلهٔ نزدیک‌ترین همسایه و "
        "شاخص کلارک–ایوانز نسبت به تصادفی کامل، مساحت و محیط پوستهٔ "
        "محدب، و با Values شاخص موران برای خودهمبستگی فضایی و شبکهٔ "
        "درون‌یابی IDW روی کادر نقاط (Z سطرها از جنوب به شمال، gx و gy "
        "به کیلومتر نسبت به مرکز میانگین). R کوچک‌تر از ۱ خوشه‌ای و "
        "بزرگ‌تر از ۱ پراکندهٔ منظم است؛ مساحت مرجع پیش‌فرض پوستهٔ "
        "محدب است و با 'AreaKm2' مساحت ناحیهٔ مطالعه داده می‌شود.\n"
        "مثال: info = gispoints([35.7 35.9 35.5 35.8], "
        "[51.4 51.6 51.2 51.3], 'Values', [10 20 5 15])",
        (-1, 4), CAT)}
