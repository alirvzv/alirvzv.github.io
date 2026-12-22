"""Phase 268: great-circle distance and bearing (geodist, geodest).

Haversine distance on a spherical Earth of mean radius 6371.0088 km
(IUGG), numerically stable for small separations, plus the initial
bearing clockwise from north.  geodest is the inverse problem:
destination point from start, bearing and distance.  Inputs broadcast
(scalars against arrays); latitudes must lie in [-90, 90] and
longitudes in [-180, 180].
"""
import math

_R_KM = 6371.0088


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]

    def angles(name, values):
        arrays = []
        for label, v in values:
            try:
                arr = H["as_array"](v)
            except EvalError:
                arr = None
            if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                    or arr.size == 0 or np.iscomplexobj(arr):
                raise EvalError(f"{name}: {label} باید ماتریس عددی "
                                "حقیقی ناتهی باشد")
            arr = arr.astype(float)
            if not np.all(np.isfinite(arr)):
                raise EvalError(f"{name}: {label} باید متناهی باشد")
            arrays.append(arr)
        try:
            return np.broadcast_arrays(*arrays)
        except ValueError:
            raise EvalError(f"{name}: ابعاد ورودی‌ها با هم نمی‌خواند؛ "
                            "اسکالر یا هم‌اندازه باشند") from None

    def check_lat_lon(name, lat, lon):
        if np.any(lat < -90) or np.any(lat > 90):
            raise EvalError(f"{name}: عرض جغرافیایی میان ‎-90‎ و 90 "
                            "درجه است")
        if np.any(lon < -180) or np.any(lon > 180):
            raise EvalError(f"{name}: طول جغرافیایی میان ‎-180‎ و 180 "
                            "درجه است")

    def geodist(it, a):
        if len(a) != 4:
            raise EvalError("geodist چهار ورودی می‌خواهد: "
                            "[d, brg] = geodist(lat1, lon1, lat2, lon2)")
        lat1, lon1, lat2, lon2 = angles(
            "geodist", [("lat1", a[0]), ("lon1", a[1]),
                        ("lat2", a[2]), ("lon2", a[3])])
        check_lat_lon("geodist", lat1, lon1)
        check_lat_lon("geodist", lat2, lon2)
        p1, p2 = np.radians(lat1), np.radians(lat2)
        dp = p2 - p1
        dl = np.radians(lon2 - lon1)
        h = np.sin(dp / 2) ** 2 \
            + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
        dist = 2 * _R_KM * np.arcsin(np.minimum(1.0, np.sqrt(h)))
        y = np.sin(dl) * np.cos(p2)
        x = np.cos(p1) * np.sin(p2) \
            - np.sin(p1) * np.cos(p2) * np.cos(dl)
        bearing = (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0
        # Coincident points have no bearing; report 0 by convention.
        bearing = np.where(dist == 0, 0.0, bearing)
        return multi_out(it, [np.atleast_2d(dist),
                              np.atleast_2d(bearing)])

    def geodest(it, a):
        if len(a) != 4:
            raise EvalError("geodest چهار ورودی می‌خواهد: "
                            "[lat2, lon2] = geodest(lat, lon, bearing, "
                            "distKm)")
        lat, lon, brg, dist = angles(
            "geodest", [("lat", a[0]), ("lon", a[1]),
                        ("bearing", a[2]), ("distKm", a[3])])
        check_lat_lon("geodest", lat, lon)
        if np.any(dist < 0):
            raise EvalError("geodest: فاصله نمی‌تواند منفی باشد")
        p1 = np.radians(lat)
        l1 = np.radians(lon)
        theta = np.radians(brg % 360.0)
        delta = dist / _R_KM
        p2 = np.arcsin(np.sin(p1) * np.cos(delta)
                       + np.cos(p1) * np.sin(delta) * np.cos(theta))
        l2 = l1 + np.arctan2(
            np.sin(theta) * np.sin(delta) * np.cos(p1),
            np.cos(delta) - np.sin(p1) * np.sin(p2))
        lat2 = np.degrees(p2)
        lon2 = (np.degrees(l2) + 540.0) % 360.0 - 180.0
        return multi_out(it, [np.atleast_2d(lat2),
                              np.atleast_2d(lon2)])

    return {
        "geodist": (
            geodist,
            "[d, brg] = geodist(lat1, lon1, lat2, lon2)\n"
            "فاصلهٔ دایرهٔ عظیمه به کیلومتر با فرمول هاورساین (شعاع میانگین "
            "زمین 6371.0088 کیلومتر) و سمت آغازین به درجه از شمال در جهت "
            "ساعت‌گرد؛ ورودی‌ها اسکالر یا هم‌اندازه پخش می‌شوند.\n"
            "مثال: [d, brg] = geodist(35.6892, 51.3890, 32.6546, 51.6680)",
            (4, 2), "زمان و مکان"),
        "geodest": (
            geodest,
            "[lat2, lon2] = geodest(lat, lon, bearing, distKm)\n"
            "نقطهٔ مقصد روی کرهٔ زمین از نقطهٔ آغاز، سمت (درجه از شمال) و "
            "فاصله به کیلومتر؛ وارون geodist است و طول جغرافیایی را در "
            "بازهٔ ‎-180‎ تا 180 برمی‌گرداند.\n"
            "مثال: [lat2, lon2] = geodest(35.6892, 51.3890, 180, 100)",
            (4, 2), "زمان و مکان"),
    }
