"""Phase 663: revgeocode -- offline reverse/forward geocoding.

Built-in gazetteer of the 31 Iranian provincial capitals (WGS84).
Reverse mode finds the nearest place(s) to a coordinate with
haversine distance and initial bearing; forward mode resolves a
Persian or English place name (exact or unique substring, tolerant
of Arabic ي/ك spellings) to coordinates.  A caller-supplied
gazetteer ('Places' Mx2 lat/lon plus 'Names' cell) replaces the
built-in one, so the engine works for any local place list offline.
"""
import math

# name_fa, name_en, lat, lon -- provincial capitals of Iran.
_CAPITALS = [
    ("تهران", "Tehran", 35.6892, 51.3890),
    ("مشهد", "Mashhad", 36.2605, 59.6168),
    ("اصفهان", "Isfahan", 32.6546, 51.6680),
    ("شیراز", "Shiraz", 29.5918, 52.5837),
    ("تبریز", "Tabriz", 38.0800, 46.2919),
    ("قم", "Qom", 34.6416, 50.8746),
    ("اهواز", "Ahvaz", 31.3183, 48.6706),
    ("کرمانشاه", "Kermanshah", 34.3142, 47.0650),
    ("ارومیه", "Urmia", 37.5527, 45.0761),
    ("رشت", "Rasht", 37.2808, 49.5832),
    ("زاهدان", "Zahedan", 29.4963, 60.8629),
    ("همدان", "Hamadan", 34.7992, 48.5146),
    ("کرمان", "Kerman", 30.2907, 57.0679),
    ("یزد", "Yazd", 31.8974, 54.3569),
    ("اردبیل", "Ardabil", 38.2498, 48.2933),
    ("بندرعباس", "Bandar Abbas", 27.1832, 56.2666),
    ("اراک", "Arak", 34.0954, 49.7013),
    ("قزوین", "Qazvin", 36.2688, 50.0041),
    ("زنجان", "Zanjan", 36.6769, 48.4963),
    ("سنندج", "Sanandaj", 35.3219, 46.9862),
    ("خرم‌آباد", "Khorramabad", 33.4878, 48.3558),
    ("گرگان", "Gorgan", 36.8456, 54.4393),
    ("ساری", "Sari", 36.5633, 53.0601),
    ("شهرکرد", "Shahrekord", 32.3256, 50.8644),
    ("بیرجند", "Birjand", 32.8649, 59.2262),
    ("بجنورد", "Bojnord", 37.4747, 57.3290),
    ("ایلام", "Ilam", 33.6374, 46.4227),
    ("یاسوج", "Yasuj", 30.6684, 51.5880),
    ("بوشهر", "Bushehr", 28.9234, 50.8203),
    ("سمنان", "Semnan", 35.5729, 53.3953),
    ("کرج", "Karaj", 35.8400, 50.9391),
]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "زمان و مکان"
    OPTS = ["Places", "Names", "K", "MaxDistanceKm"]
    R_EARTH = 6371.0088

    def norm(s):
        s = s.strip().lower()
        s = s.replace("ي", "ی").replace("ك", "ک").replace("‌", "")
        return "".join(s.split())

    def gazetteer(opts):
        if "Places" not in opts and "Names" not in opts:
            return list(_CAPITALS)
        if "Places" not in opts or "Names" not in opts:
            raise EvalError("revgeocode: Places و Names با هم می‌آیند")
        a = H["as_array"](opts["Places"])
        if isinstance(a, str):
            raise EvalError("revgeocode: Places ماتریس عددی Mx2 است")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.shape[1] != 2 or a.shape[0] == 0 \
                or a.shape[0] > 100000 or not np.all(np.isfinite(a)):
            raise EvalError("revgeocode: Places ماتریس متناهی Mx2 "
                            "[lat lon] است")
        if np.any((a[:, 0] < -90) | (a[:, 0] > 90)) \
                or np.any((a[:, 1] < -180) | (a[:, 1] > 180)):
            raise EvalError("revgeocode: مختصات Places بیرون بازهٔ "
                            "جغرافیایی است")
        names_v = opts["Names"]
        if isinstance(names_v, H["CellArray"]):
            flat = [names_v.data[i][j]
                    for i in range(names_v.shape[0])
                    for j in range(names_v.shape[1])]
        elif isinstance(names_v, str):
            flat = [names_v]
        else:
            raise EvalError("revgeocode: Names سلول‌آرایهٔ رشته‌هاست")
        if len(flat) != a.shape[0] \
                or not all(isinstance(s, str) and s for s in flat):
            raise EvalError("revgeocode: Names هم‌شمار سطرهای Places و "
                            "رشته‌های ناتهی است")
        return [(flat[i], flat[i], float(a[i, 0]), float(a[i, 1]))
                for i in range(a.shape[0])]

    def dist_bearing(lat1, lon1, lat2, lon2):
        p1, p2 = math.radians(lat1), math.radians(lat2)
        dp = p2 - p1
        dl = math.radians(lon2 - lon1)
        h = math.sin(dp / 2) ** 2 \
            + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        d = 2 * R_EARTH * math.asin(min(1.0, math.sqrt(h)))
        brg = math.degrees(math.atan2(
            math.sin(dl) * math.cos(p2),
            math.cos(p1) * math.sin(p2)
            - math.sin(p1) * math.cos(p2) * math.cos(dl))) % 360.0
        return d, brg

    def revgeocode(it, a):
        if len(a) < 1:
            raise EvalError("revgeocode: [name, info] = "
                            "revgeocode(lat, lon) یا [lat, lon, info] = "
                            "revgeocode('تهران')")
        first_text = H["text_of"](a[0])
        # Options start after 1 arg (forward) or 2 args (reverse).
        npos = 1 if first_text is not None else 2
        if len(a) < npos:
            raise EvalError("revgeocode: [name, info] = "
                            "revgeocode(lat, lon)")
        opts = H["name_value"]("revgeocode", list(a[npos:]), OPTS)
        places = gazetteer(opts)
        k = 1
        if "K" in opts:
            kf = float(H["scalar"](opts["K"]))
            if kf != int(kf) or not 1 <= kf <= len(places):
                raise EvalError("revgeocode: K صحیح میان 1 و شمار "
                                "مکان‌هاست")
            k = int(kf)
        max_d = float(H["scalar"](opts["MaxDistanceKm"])) \
            if "MaxDistanceKm" in opts else math.inf
        if max_d <= 0:
            raise EvalError("revgeocode: MaxDistanceKm مثبت است")

        def num(val):
            return np.array([[float(val)]])

        if first_text is not None:
            q = norm(first_text)
            if not q:
                raise EvalError("revgeocode: نام مکان ناتهی است")
            exact = [i for i, p in enumerate(places)
                     if norm(p[0]) == q or norm(p[1]) == q]
            hits = exact or [i for i, p in enumerate(places)
                             if q in norm(p[0]) or q in norm(p[1])]
            if not hits:
                raise EvalError(f"revgeocode: مکانی با نام "
                                f"«{first_text}» در فهرست نیست")
            if len(hits) > 1:
                names = "، ".join(places[i][0] for i in hits[:8])
                raise EvalError(f"revgeocode: نام «{first_text}» مبهم "
                                f"است: {names}")
            i = hits[0]
            fa, en, la, lo = places[i]
            fields = ["name", "nameEn", "lat", "lon", "index",
                      "gazetteerSize"]
            row = {"name": fa, "nameEn": en, "lat": num(la),
                   "lon": num(lo), "index": num(i + 1),
                   "gazetteerSize": num(len(places))}
            info = H["StructArray"](fields, [[row]])
            return H["multi_out"](it, [num(la), num(lo), info])

        def arr(v, what):
            x = H["as_array"](v)
            if isinstance(x, str):
                raise EvalError(f"revgeocode: {what} عددی است")
            x = np.asarray(x, dtype=float)
            if x.size == 0 or x.size > 10000 \
                    or not np.all(np.isfinite(x)):
                raise EvalError(f"revgeocode: {what} آرایهٔ متناهی "
                                "ناتهی است")
            return x

        lat = arr(a[0], "lat")
        lon = arr(a[1], "lon")
        try:
            lat, lon = np.broadcast_arrays(lat, lon)
        except ValueError:
            raise EvalError("revgeocode: lat و lon هم‌اندازه یا "
                            "اسکالرند") from None
        if np.any((lat < -90) | (lat > 90)) \
                or np.any((lon < -180) | (lon > 180)):
            raise EvalError("revgeocode: مختصات بیرون بازهٔ جغرافیایی "
                            "است")
        scalar_in = lat.size == 1
        if k > 1 and not scalar_in:
            raise EvalError("revgeocode: K بزرگ‌تر از 1 فقط با یک "
                            "نقطهٔ اسکالر است")
        plat = np.array([p[2] for p in places])
        plon = np.array([p[3] for p in places])

        names_out, dist_out, brg_out, idx_out = [], [], [], []
        k_names, k_dist, k_brg = [], [], []
        for la, lo in zip(lat.ravel(), lon.ravel()):
            ds = np.empty(len(places))
            bs = np.empty(len(places))
            for i in range(len(places)):
                ds[i], bs[i] = dist_bearing(float(la), float(lo),
                                            float(plat[i]),
                                            float(plon[i]))
            order = np.argsort(ds, kind="stable")
            best = int(order[0])
            within = ds[best] <= max_d
            names_out.append(places[best][0] if within else "")
            dist_out.append(float(ds[best]))
            brg_out.append(float(bs[best]))
            idx_out.append(best + 1)
            if scalar_in:
                k_names = [places[int(j)][0] for j in order[:k]]
                k_dist = [float(ds[j]) for j in order[:k]]
                k_brg = [float(bs[j]) for j in order[:k]]

        shape = lat.shape
        fields = ["name", "nameEn", "distanceKm", "bearingDeg",
                  "index", "placeLat", "placeLon", "withinRadius",
                  "kNames", "kDistancesKm", "kBearingsDeg",
                  "gazetteerSize"]
        if scalar_in:
            best = idx_out[0] - 1
            row = {
                "name": names_out[0],
                "nameEn": places[best][1] if names_out[0] else "",
                "distanceKm": num(dist_out[0]),
                "bearingDeg": num(brg_out[0]),
                "index": num(idx_out[0]),
                "placeLat": num(plat[best]),
                "placeLon": num(plon[best]),
                "withinRadius": H["logical_scalar"](
                    dist_out[0] <= max_d),
                "kNames": H["CellArray"]([k_names]),
                "kDistancesKm": np.array(k_dist).reshape(1, -1),
                "kBearingsDeg": np.array(k_brg).reshape(1, -1),
                "gazetteerSize": num(len(places)),
            }
            name_out = names_out[0]
        else:
            row = {
                "name": H["CellArray"]([names_out]),
                "nameEn": H["CellArray"]([
                    [places[i - 1][1] if nm else ""
                     for i, nm in zip(idx_out, names_out)]]),
                "distanceKm": np.array(dist_out).reshape(shape),
                "bearingDeg": np.array(brg_out).reshape(shape),
                "index": np.array(idx_out, dtype=float).reshape(shape),
                "placeLat": plat[np.array(idx_out) - 1].reshape(shape),
                "placeLon": plon[np.array(idx_out) - 1].reshape(shape),
                "withinRadius": np.array(
                    [d <= max_d for d in dist_out]).reshape(shape),
                "kNames": H["CellArray"]([names_out]),
                "kDistancesKm": np.array(dist_out).reshape(1, -1),
                "kBearingsDeg": np.array(brg_out).reshape(1, -1),
                "gazetteerSize": num(len(places)),
            }
            name_out = H["CellArray"]([names_out])
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [name_out, info])

    return {"revgeocode": (
        revgeocode,
        "[name, info] = revgeocode(lat, lon, 'K', 3)  یا  "
        "[lat, lon, info] = revgeocode('تهران')\n"
        "ژئوکدینگ معکوس و مستقیم آفلاین روی فهرست ۳۱ مرکز استان ایران: "
        "نزدیک‌ترین مکان با فاصلهٔ هاورساین (کیلومتر) و سمت آغازین، "
        "K نزدیک‌ترین مکان در info، و سقف فاصله با MaxDistanceKm "
        "(بیرون آن نام تهی و withinRadius نادرست است). نام فارسی یا "
        "انگلیسی و زیررشتهٔ یکتا پذیرفته می‌شود. فهرست دلخواه با "
        "'Places' ماتریس Mx2 و 'Names' سلول نام‌ها جایگزین می‌شود.\n"
        "مثال: [name, info] = revgeocode(35.6892, 51.3890, 'K', 3)",
        (-1, 3), CAT)}
