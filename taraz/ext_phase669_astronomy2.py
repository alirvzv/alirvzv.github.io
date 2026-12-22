"""Phase 669: planetpos -- planetary positions from Keplerian elements.

JPL approximate Keplerian elements and rates (Standish, valid
1800-2050) for the eight planets; Kepler's equation solved by
Newton iteration.  Returns heliocentric ecliptic J2000 coordinates
(AU) and an info struct with orbital elements, true anomaly,
distance, ecliptic longitude/latitude, period, perihelion/aphelion,
and geocentric distance, RA/Dec and solar elongation.
"""
import math
from datetime import datetime

# name_fa, name_en, a, e, I, L, long.peri, long.node,
# rates per Julian century in same order.
_PLANETS = [
    ("عطارد", "Mercury", 0.38709927, 0.20563593, 7.00497902,
     252.25032350, 77.45779628, 48.33076593,
     0.00000037, 0.00001906, -0.00594749, 149472.67411175,
     0.16047689, -0.12534081),
    ("زهره", "Venus", 0.72333566, 0.00677672, 3.39467605,
     181.97909950, 131.60246718, 76.67984255,
     0.00000390, -0.00004107, -0.00078890, 58517.81538729,
     0.00268329, -0.27769418),
    ("زمین", "Earth", 1.00000261, 0.01671123, -0.00001531,
     100.46457166, 102.93768193, 0.0,
     0.00000562, -0.00004392, -0.01294668, 35999.37244981,
     0.32327364, 0.0),
    ("مریخ", "Mars", 1.52371034, 0.09339410, 1.84969142,
     -4.55343205, -23.94362959, 49.55953891,
     0.00001847, 0.00007882, -0.00813131, 19140.30268499,
     0.44441088, -0.29257343),
    ("مشتری", "Jupiter", 5.20288700, 0.04838624, 1.30439695,
     34.39644051, 14.72847983, 100.47390909,
     -0.00011607, -0.00013253, -0.00183714, 3034.74612775,
     0.21252668, 0.20469106),
    ("زحل", "Saturn", 9.53667594, 0.05386179, 2.48599187,
     49.95424423, 92.59887831, 113.66242448,
     -0.00125060, -0.00050991, 0.00193609, 1222.49362201,
     -0.41897216, -0.28867794),
    ("اورانوس", "Uranus", 19.18916464, 0.04725744, 0.77263783,
     313.23810451, 170.95427630, 74.01692503,
     -0.00196176, -0.00004397, -0.00242939, 428.48202785,
     0.40805281, 0.04240589),
    ("نپتون", "Neptune", 30.06992276, 0.00859048, 1.77004347,
     -55.12002969, 44.96476227, 131.78422574,
     0.00026291, 0.00005105, 0.00035372, 218.45945325,
     -0.32241464, -0.00508664),
]


def _position(idx, jd):
    p = _PLANETS[idx]
    T = (jd - 2451545.0) / 36525.0
    a = p[2] + p[8] * T
    e = p[3] + p[9] * T
    inc = p[4] + p[10] * T
    L = p[5] + p[11] * T
    varpi = p[6] + p[12] * T
    node = p[7] + p[13] * T
    omega = varpi - node
    M = (L - varpi + 180.0) % 360.0 - 180.0
    e_star = 57.29577951308232 * e
    E = M + e_star * math.sin(math.radians(M))
    for _ in range(50):
        dM = M - (E - e_star * math.sin(math.radians(E)))
        dE = dM / (1 - e * math.cos(math.radians(E)))
        E += dE
        if abs(dE) < 1e-10:
            break
    xp = a * (math.cos(math.radians(E)) - e)
    yp = a * math.sqrt(1 - e ** 2) * math.sin(math.radians(E))
    r = math.hypot(xp, yp)
    nu = math.degrees(math.atan2(yp, xp))
    cw, sw = math.cos(math.radians(omega)), math.sin(math.radians(omega))
    cO, sO = math.cos(math.radians(node)), math.sin(math.radians(node))
    ci, si = math.cos(math.radians(inc)), math.sin(math.radians(inc))
    x = (cw * cO - sw * sO * ci) * xp + (-sw * cO - cw * sO * ci) * yp
    y = (cw * sO + sw * cO * ci) * xp + (-sw * sO + cw * cO * ci) * yp
    z = (sw * si) * xp + (cw * si) * yp
    return {
        "a": a, "e": e, "inc": inc, "L": L % 360.0, "varpi": varpi,
        "node": node, "M": M, "E": E, "nu": nu, "r": r,
        "xyz": (x, y, z),
    }


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "زمان و مکان"

    def planetpos(it, a):
        if len(a) != 2:
            raise EvalError("planetpos: [xyz, info] = planetpos('Mars', "
                            "'2026-12-22')")
        name_t = H["text_of"](a[0])
        idx = None
        if name_t is not None:
            q = name_t.strip().lower().replace("ي", "ی") \
                .replace("ك", "ک")
            for i, p in enumerate(_PLANETS):
                if q in (p[0], p[1].lower()):
                    idx = i
                    break
            if idx is None:
                raise EvalError("planetpos: نام سیاره فارسی یا انگلیسی "
                                "است: عطارد، زهره، زمین، مریخ، مشتری، "
                                "زحل، اورانوس، نپتون")
        else:
            f = float(H["scalar"](a[0]))
            if f != int(f) or not 1 <= f <= 8:
                raise EvalError("planetpos: شمارهٔ سیاره میان 1 و 8 "
                                "است")
            idx = int(f) - 1
        date_t = H["text_of"](a[1])
        if date_t is not None:
            when = None
            for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S",
                        "%Y-%m-%d"):
                try:
                    when = datetime.strptime(date_t.strip(), fmt)
                    break
                except ValueError:
                    continue
            if when is None:
                raise EvalError("planetpos: تاریخ مانند '2026-12-22' یا "
                                "'2026-12-22 12:00' به وقت UTC است")
            if not 1800 <= when.year <= 2050:
                raise EvalError("planetpos: عناصر کپلری برای سال‌های "
                                "1800 تا 2050 معتبرند")
            # Julian date from civil datetime (UTC).
            y, m = when.year, when.month
            d = when.day + (when.hour + when.minute / 60.0
                            + when.second / 3600.0) / 24.0
            if m <= 2:
                y -= 1
                m += 12
            A_ = y // 100
            B_ = 2 - A_ + A_ // 4
            jd = (math.floor(365.25 * (y + 4716))
                  + math.floor(30.6001 * (m + 1)) + d + B_ - 1524.5)
        else:
            jd = float(H["scalar"](a[1]))
            if not 2378497.5 <= jd <= 2469807.5:
                raise EvalError("planetpos: روز ژولیانی بیرون بازهٔ "
                                "اعتبار عناصر (1800 تا 2050) است")

        pos = _position(idx, jd)
        x, y, z = pos["xyz"]
        r = pos["r"]
        ecl_lon = math.degrees(math.atan2(y, x)) % 360.0
        ecl_lat = math.degrees(math.asin(z / r))

        earth = _position(2, jd)
        ex, ey, ez = earth["xyz"]
        gx, gy, gz = x - ex, y - ey, z - ez
        geo_dist = math.sqrt(gx ** 2 + gy ** 2 + gz ** 2)
        if idx == 2:
            ra = dec = elongation = float("nan")
            geo_dist = 0.0
        else:
            eps = math.radians(23.4392911)
            qx = gx
            qy = gy * math.cos(eps) - gz * math.sin(eps)
            qz = gy * math.sin(eps) + gz * math.cos(eps)
            ra = math.degrees(math.atan2(qy, qx)) % 360.0
            dec = math.degrees(math.asin(qz / geo_dist))
            # Elongation: angle Sun-Earth-planet as seen from Earth.
            sx, sy, sz = -ex, -ey, -ez
            cos_el = (gx * sx + gy * sy + gz * sz) \
                / (geo_dist * earth["r"])
            elongation = math.degrees(
                math.acos(max(-1.0, min(1.0, cos_el))))

        def num(val):
            return np.array([[float(val)]])

        fa, en = _PLANETS[idx][0], _PLANETS[idx][1]
        fields = ["name", "nameEn", "julianDate", "semiMajorAxisAU",
                  "eccentricity", "inclinationDeg", "meanLongitudeDeg",
                  "longPerihelionDeg", "longNodeDeg", "meanAnomalyDeg",
                  "trueAnomalyDeg", "distanceAU", "eclipticLonDeg",
                  "eclipticLatDeg", "periodYears", "perihelionAU",
                  "aphelionAU", "geocentricDistanceAU", "raDeg",
                  "decDeg", "elongationDeg", "lightTimeMin"]
        row = {
            "name": fa,
            "nameEn": en,
            "julianDate": num(jd),
            "semiMajorAxisAU": num(pos["a"]),
            "eccentricity": num(pos["e"]),
            "inclinationDeg": num(pos["inc"]),
            "meanLongitudeDeg": num(pos["L"]),
            "longPerihelionDeg": num(pos["varpi"] % 360.0),
            "longNodeDeg": num(pos["node"] % 360.0),
            "meanAnomalyDeg": num(pos["M"]),
            "trueAnomalyDeg": num(pos["nu"]),
            "distanceAU": num(r),
            "eclipticLonDeg": num(ecl_lon),
            "eclipticLatDeg": num(ecl_lat),
            "periodYears": num(pos["a"] ** 1.5),
            "perihelionAU": num(pos["a"] * (1 - pos["e"])),
            "aphelionAU": num(pos["a"] * (1 + pos["e"])),
            "geocentricDistanceAU": num(geo_dist),
            "raDeg": num(ra),
            "decDeg": num(dec),
            "elongationDeg": num(elongation),
            "lightTimeMin": num(geo_dist * 8.316746397),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [np.array([[x, y, z]]), info])

    return {"planetpos": (
        planetpos,
        "[xyz, info] = planetpos('Mars', '2026-12-22 12:00')\n"
        "موقعیت سیاره و مدار آن با عناصر کپلری تقریبی JPL (معتبر 1800 "
        "تا 2050): مختصات خورشیدمرکزی دایرةالبروجی J2000 به واحد نجومی، "
        "و info با نیم‌قطر بزرگ و خروج از مرکز و میل مدار، ناهنجاری "
        "میانگین و حقیقی، فاصله از خورشید، طول و عرض دایرةالبروجی، دورهٔ "
        "مداری، حضیض و اوج، و فاصله و بعد و میل زمین‌مرکزی و کشیدگی از "
        "خورشید. نام فارسی یا انگلیسی یا شمارهٔ 1 تا 8، و تاریخ UTC یا "
        "روز ژولیانی پذیرفته می‌شود.\n"
        "مثال: [xyz, info] = planetpos('مریخ', '2026-12-22')",
        (2, 2), CAT)}
