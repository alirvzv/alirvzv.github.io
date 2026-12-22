"""Phase 662: mapproj -- map projections, forward and inverse.

WGS84 ellipsoidal Mercator, UTM (Snyder series, automatic zone,
scale factor and meridian convergence), ellipsoidal Lambert
conformal conic with two standard parallels, equirectangular and
spherical azimuthal equidistant.  Forward maps (lat, lon) degrees to
(x, y) metres; 'Inverse', true maps metres back to degrees.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "زمان و مکان"
    OPTS = ["Type", "Inverse", "Zone", "Lat1", "Lat2", "Lat0", "Lon0",
            "South"]
    A = 6378137.0
    F = 1.0 / 298.257223563
    E2 = F * (2 - F)
    E = math.sqrt(E2)

    def arr(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"mapproj: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"mapproj: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.size == 0 or a.size > 100000 or not np.all(np.isfinite(a)):
            raise EvalError(f"mapproj: {what} آرایهٔ متناهی ناتهی است")
        return a

    def opt_scalar(opts, key, default):
        if key not in opts:
            return default
        try:
            return float(H["scalar"](opts[key]))
        except EvalError:
            raise EvalError(f"mapproj: {key} عدد اسکالر است") from None

    def wrap180(d):
        return (d + 180.0) % 360.0 - 180.0

    def wrap180p(d):
        # (-180, 180] so lon=180 maps to +pi*a, not -pi*a.
        return 180.0 - (180.0 - d) % 360.0

    def mapproj(it, a):
        if len(a) < 2:
            raise EvalError("mapproj: [x, y, info] = mapproj(lat, lon, "
                            "'Type', 'utm')")
        u = arr(a[0], "ورودی نخست")
        v = arr(a[1], "ورودی دوم")
        try:
            u, v = np.broadcast_arrays(u, v)
        except ValueError:
            raise EvalError("mapproj: دو ورودی هم‌اندازه یا اسکالرند") \
                from None
        u, v = u.astype(float), v.astype(float)
        opts = H["name_value"]("mapproj", list(a[2:]), OPTS)
        typ = H["text_of"](opts["Type"]) if "Type" in opts else "utm"
        if typ is None:
            raise EvalError("mapproj: Type رشته است")
        typ = typ.strip().lower()
        aliases = {"merc": "mercator", "lcc": "lambert",
                   "lambertconic": "lambert", "eqc": "equirect",
                   "equirectangular": "equirect",
                   "azeq": "azimuthal", "azimuthalequidistant": "azimuthal"}
        typ = aliases.get(typ, typ)
        if typ not in ("utm", "mercator", "lambert", "equirect",
                       "azimuthal"):
            raise EvalError("mapproj: Type یکی از utm و mercator و "
                            "lambert و equirect و azimuthal است")
        inverse = False
        if "Inverse" in opts:
            iv = opts["Inverse"]
            inverse = bool(np.asarray(H["as_array"](iv)).ravel()[0]) \
                if not isinstance(iv, str) else iv.strip().lower() \
                in ("true", "1", "yes")
        lat1 = opt_scalar(opts, "Lat1", 30.0)
        lat2 = opt_scalar(opts, "Lat2", 60.0)
        lat0 = opt_scalar(opts, "Lat0", 0.0)
        lon0 = opt_scalar(opts, "Lon0", 0.0)
        for nm, val in (("Lat1", lat1), ("Lat2", lat2), ("Lat0", lat0)):
            if not -90 < val < 90:
                raise EvalError(f"mapproj: {nm} میان ‎-90‎ و 90 است")

        zone = float("nan")
        scale = np.full(u.shape, np.nan)
        conv = np.full(u.shape, np.nan)

        if not inverse:
            lat, lon = u, v
            if np.any((lat < -90) | (lat > 90)):
                raise EvalError("mapproj: عرض جغرافیایی میان ‎-90‎ و "
                                "90 است")
            if np.any((lon < -180) | (lon > 180)):
                raise EvalError("mapproj: طول جغرافیایی میان ‎-180‎ و "
                                "180 است")
            phi = np.radians(lat)
            if typ == "mercator":
                if np.any(np.abs(lat) > 85.05112878):
                    raise EvalError("mapproj: مرکاتور تا عرض "
                                    "‎±85.0511‎ درجه تعریف عملی دارد")
                x = A * np.radians(wrap180p(lon - lon0))
                s = np.sin(phi)
                y = A * np.log(np.tan(np.pi / 4 + phi / 2)
                               * ((1 - E * s) / (1 + E * s)) ** (E / 2))
                scale = 1.0 / np.cos(phi)
            elif typ == "utm":
                if np.any((lat < -80) | (lat > 84)):
                    raise EvalError("mapproj: UTM برای عرض ‎-80‎ تا 84 "
                                    "درجه است")
                if "Zone" in opts:
                    zone = opt_scalar(opts, "Zone", 0)
                    if zone != int(zone) or not 1 <= zone <= 60:
                        raise EvalError("mapproj: Zone صحیح میان 1 و 60 "
                                        "است")
                    zone = int(zone)
                else:
                    zone = int(np.floor((float(lon.ravel()[0]) + 180)
                                        / 6) + 1)
                lam0 = math.radians(zone * 6 - 183)
                k0 = 0.9996
                ep2 = E2 / (1 - E2)
                s, c, t = np.sin(phi), np.cos(phi), np.tan(phi)
                N = A / np.sqrt(1 - E2 * s ** 2)
                T = t ** 2
                C = ep2 * c ** 2
                Ac = np.radians(wrap180(lon)) - lam0
                Ac = (Ac + np.pi) % (2 * np.pi) - np.pi
                Ac = Ac * c
                M = A * ((1 - E2 / 4 - 3 * E2 ** 2 / 64
                          - 5 * E2 ** 3 / 256) * phi
                         - (3 * E2 / 8 + 3 * E2 ** 2 / 32
                            + 45 * E2 ** 3 / 1024) * np.sin(2 * phi)
                         + (15 * E2 ** 2 / 256 + 45 * E2 ** 3 / 1024)
                         * np.sin(4 * phi)
                         - (35 * E2 ** 3 / 3072) * np.sin(6 * phi))
                x = 500000 + k0 * N * (Ac + (1 - T + C) * Ac ** 3 / 6
                                       + (5 - 18 * T + T ** 2 + 72 * C
                                          - 58 * ep2) * Ac ** 5 / 120)
                y = k0 * (M + N * t * (Ac ** 2 / 2
                                       + (5 - T + 9 * C + 4 * C ** 2)
                                       * Ac ** 4 / 24
                                       + (61 - 58 * T + T ** 2 + 600 * C
                                          - 330 * ep2) * Ac ** 6 / 720))
                y = np.where(lat < 0, y + 10000000.0, y)
                dl = np.radians(wrap180(lon)) - lam0
                dl = (dl + np.pi) % (2 * np.pi) - np.pi
                scale = k0 * (1 + (1 + C) * (dl * c) ** 2 / 2)
                conv = np.degrees(np.arctan(np.tan(dl) * s))
            elif typ == "lambert":
                if lat1 == -lat2:
                    raise EvalError("mapproj: Lat1 و Lat2 قرینه نمی‌شوند")
                def m_of(p):
                    return np.cos(p) / np.sqrt(1 - E2 * np.sin(p) ** 2)
                def t_of(p):
                    s = np.sin(p)
                    return np.tan(np.pi / 4 - p / 2) / \
                        (((1 - E * s) / (1 + E * s)) ** (E / 2))
                p1, p2, p0 = map(math.radians, (lat1, lat2, lat0))
                if abs(lat1 - lat2) < 1e-12:
                    n = math.sin(p1)
                else:
                    n = (math.log(m_of(p1) / m_of(p2))
                         / math.log(t_of(p1) / t_of(p2)))
                if abs(n) < 1e-12:
                    raise EvalError("mapproj: مخروط لامبرت با این "
                                    "مدارهای استاندارد تباهیده است")
                Fc = m_of(p1) / (n * t_of(p1) ** n)
                rho0 = A * Fc * t_of(p0) ** n
                rho = A * Fc * t_of(phi) ** n
                theta = n * np.radians(wrap180p(lon - lon0))
                x = rho * np.sin(theta)
                y = rho0 - rho * np.cos(theta)
                scale = n * rho / (A * m_of(phi))
                conv = np.degrees(theta)
            elif typ == "equirect":
                x = A * math.cos(math.radians(lat1)) \
                    * np.radians(wrap180p(lon - lon0))
                y = A * (phi - math.radians(lat0))
                scale = math.cos(math.radians(lat1)) / np.cos(phi)
            else:  # azimuthal equidistant, spherical
                p0 = math.radians(lat0)
                dl = np.radians(wrap180(lon - lon0))
                cosc = math.sin(p0) * np.sin(phi) \
                    + math.cos(p0) * np.cos(phi) * np.cos(dl)
                cc = np.arccos(np.clip(cosc, -1, 1))
                kk = np.where(cc < 1e-12, 1.0,
                              cc / np.maximum(np.sin(cc), 1e-300))
                x = A * kk * np.cos(phi) * np.sin(dl)
                y = A * kk * (math.cos(p0) * np.sin(phi)
                              - math.sin(p0) * np.cos(phi) * np.cos(dl))
                scale = np.where(cc < 1e-12, 1.0,
                                 cc / np.maximum(np.sin(cc), 1e-300))
            out1, out2 = x, y
        else:
            x, y = u, v
            if typ == "mercator":
                lon = wrap180(lon0 + np.degrees(x / A))
                t = np.exp(-y / A)
                phi = np.pi / 2 - 2 * np.arctan(t)
                for _ in range(12):
                    s = np.sin(phi)
                    phi = np.pi / 2 - 2 * np.arctan(
                        t * ((1 - E * s) / (1 + E * s)) ** (E / 2))
                lat = np.degrees(phi)
            elif typ == "utm":
                if "Zone" not in opts:
                    raise EvalError("mapproj: وارون UTM به 'Zone' نیاز "
                                    "دارد")
                zone = opt_scalar(opts, "Zone", 0)
                if zone != int(zone) or not 1 <= zone <= 60:
                    raise EvalError("mapproj: Zone صحیح میان 1 و 60 است")
                zone = int(zone)
                south = False
                if "South" in opts:
                    sv = opts["South"]
                    south = bool(np.asarray(
                        H["as_array"](sv)).ravel()[0]) \
                        if not isinstance(sv, str) else \
                        sv.strip().lower() in ("true", "1", "yes")
                yy = y - 10000000.0 if south else y
                k0 = 0.9996
                ep2 = E2 / (1 - E2)
                M = yy / k0
                mu = M / (A * (1 - E2 / 4 - 3 * E2 ** 2 / 64
                               - 5 * E2 ** 3 / 256))
                e1 = (1 - math.sqrt(1 - E2)) / (1 + math.sqrt(1 - E2))
                p1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32)
                      * np.sin(2 * mu)
                      + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32)
                      * np.sin(4 * mu)
                      + (151 * e1 ** 3 / 96) * np.sin(6 * mu)
                      + (1097 * e1 ** 4 / 512) * np.sin(8 * mu))
                s1, c1, t1 = np.sin(p1), np.cos(p1), np.tan(p1)
                N1 = A / np.sqrt(1 - E2 * s1 ** 2)
                R1 = A * (1 - E2) / (1 - E2 * s1 ** 2) ** 1.5
                T1 = t1 ** 2
                C1 = ep2 * c1 ** 2
                D = (x - 500000) / (N1 * k0)
                phi = p1 - (N1 * t1 / R1) * (
                    D ** 2 / 2
                    - (5 + 3 * T1 + 10 * C1 - 4 * C1 ** 2 - 9 * ep2)
                    * D ** 4 / 24
                    + (61 + 90 * T1 + 298 * C1 + 45 * T1 ** 2
                       - 252 * ep2 - 3 * C1 ** 2) * D ** 6 / 720)
                lam = math.radians(zone * 6 - 183) + (
                    D - (1 + 2 * T1 + C1) * D ** 3 / 6
                    + (5 - 2 * C1 + 28 * T1 - 8 * C1 ** 2 + 8 * ep2
                       + 24 * T1 ** 2) * D ** 5 / 120) / c1
                lat = np.degrees(phi)
                lon = wrap180(np.degrees(lam))
            elif typ == "lambert":
                def m_of(p):
                    return math.cos(p) / math.sqrt(1 - E2 * math.sin(p) ** 2)
                def t_of(p):
                    s = math.sin(p)
                    return math.tan(math.pi / 4 - p / 2) / \
                        (((1 - E * s) / (1 + E * s)) ** (E / 2))
                p1, p2, p0 = map(math.radians, (lat1, lat2, lat0))
                n = math.sin(p1) if abs(lat1 - lat2) < 1e-12 else \
                    math.log(m_of(p1) / m_of(p2)) \
                    / math.log(t_of(p1) / t_of(p2))
                if abs(n) < 1e-12:
                    raise EvalError("mapproj: مخروط لامبرت تباهیده است")
                Fc = m_of(p1) / (n * t_of(p1) ** n)
                rho0 = A * Fc * t_of(p0) ** n
                rho = np.sign(n) * np.hypot(x, rho0 - y)
                theta = np.arctan2(x, rho0 - y)
                t = (rho / (A * Fc)) ** (1.0 / n)
                phi = np.pi / 2 - 2 * np.arctan(t)
                for _ in range(12):
                    s = np.sin(phi)
                    phi = np.pi / 2 - 2 * np.arctan(
                        t * ((1 - E * s) / (1 + E * s)) ** (E / 2))
                lat = np.degrees(phi)
                lon = wrap180(lon0 + np.degrees(theta / n))
            elif typ == "equirect":
                lat = lat0 + np.degrees(y / A)
                lon = wrap180(lon0 + np.degrees(
                    x / (A * math.cos(math.radians(lat1)))))
            else:
                p0 = math.radians(lat0)
                rho = np.hypot(x, y)
                cc = rho / A
                phi = np.where(
                    rho < 1e-9, p0,
                    np.arcsin(np.clip(
                        np.cos(cc) * math.sin(p0)
                        + np.where(rho < 1e-9, 0.0,
                                   y * np.sin(cc) * math.cos(p0)
                                   / np.maximum(rho, 1e-300)), -1, 1)))
                lam = math.radians(lon0) + np.arctan2(
                    x * np.sin(cc),
                    rho * math.cos(p0) * np.cos(cc)
                    - y * math.sin(p0) * np.sin(cc))
                lat = np.degrees(phi)
                lon = wrap180(np.degrees(lam))
            out1, out2 = lat, lon

        def num(val):
            return np.array([[float(val)]])

        fields = ["type", "zone", "centralMeridianDeg", "scaleFactor",
                  "convergenceDeg", "inverse"]
        row = {
            "type": typ,
            "zone": num(zone),
            "centralMeridianDeg": num(zone * 6 - 183)
            if typ == "utm" and zone == zone else num(lon0),
            "scaleFactor": np.asarray(scale, dtype=float),
            "convergenceDeg": np.asarray(conv, dtype=float),
            "inverse": H["logical_scalar"](inverse),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [np.asarray(out1, dtype=float),
                                   np.asarray(out2, dtype=float), info])

    return {"mapproj": (
        mapproj,
        "[x, y, info] = mapproj(lat, lon, 'Type', 'utm')  یا  "
        "[lat, lon] = mapproj(x, y, 'Type', 'utm', 'Zone', 39, "
        "'Inverse', true)\n"
        "تصویر نقشه روی بیضوی WGS84 و وارون آن، خروجی به متر: utm "
        "(ناحیه خودکار از طول، با ضریب مقیاس و همگرایی نصف‌النهار در "
        "info؛ برای نیم‌کرهٔ جنوبی در وارون 'South', true بدهید)، "
        "mercator بیضوی، lambert مخروطی هم‌شکل با دو مدار استاندارد "
        "Lat1 و Lat2 و مبدأ Lat0 و Lon0، equirect با مدار استاندارد "
        "Lat1، و azimuthal هم‌فاصله با مرکز Lat0 و Lon0. ورودی‌ها "
        "برداری و پخش‌پذیرند.\n"
        "مثال: [x, y, info] = mapproj(35.6892, 51.3890, 'Type', 'utm')",
        (-1, 3), CAT)}
