"""Phase 345: histogram equalisation, contrast adjustment, CLAHE.

histeq maps intensities through the cumulative histogram so the
output histogram is approximately flat; imadjust stretches a chosen
input range onto an output range with optional gamma; adapthisteq
is contrast-limited adaptive histogram equalisation (CLAHE) over
tiles with bilinear blending of the tile mappings; imhist returns
the histogram itself.  Intensities are handled in the image's own
units: histeq/adapthisteq output spans the input min..max, imhist
bins span min..max.

J = histeq(I, 64)
J = imadjust(I, [low high], [bottom top], gamma)
J = adapthisteq(I, 'NumTiles', [8 8], 'ClipLimit', 0.01)
[counts, centers] = imhist(I, 256)
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]

    def image(name, v):
        if H["text_of"](v) is not None:
            raise EvalError(f"{name}: تصویر باید ماتریس عددی باشد، نه رشته")
        try:
            arr = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: تصویر باید ماتریس عددی باشد") from None
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0:
            raise EvalError(f"{name}: تصویر خاکستری دوبعدی ناتهی می‌خواهد")
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"{name}: تصویر باید حقیقی باشد")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"{name}: تصویر باید متناهی باشد")
        return arr

    def pos_int(name, v, what, lo=2, hi=65536):
        x = float(H["scalar"](v))
        if not np.isfinite(x) or x != int(x) or not lo <= x <= hi:
            raise EvalError(f"{name}: {what} عدد صحیح میان {lo} و {hi} است")
        return int(x)

    def cdf_map(values, lo, hi, nlevels):
        """Equalisation mapping for a sample of values: returns a
        function array over nlevels bins of [lo, hi]."""
        counts, _ = np.histogram(values, bins=nlevels, range=(lo, hi))
        cdf = np.cumsum(counts).astype(float)
        cdf /= cdf[-1]
        cdf_min = cdf[counts > 0][0] if np.any(counts > 0) else 0.0
        if cdf_min >= 1.0:
            return np.linspace(lo, hi, nlevels)
        return lo + (hi - lo) * np.clip((cdf - cdf_min)
                                        / (1 - cdf_min), 0, 1)

    def apply_map(img, lo, hi, mapping):
        nlevels = len(mapping)
        idx = np.clip(((img - lo) / (hi - lo) * nlevels).astype(int),
                      0, nlevels - 1)
        return mapping[idx]

    def histeq(it, a):
        if len(a) not in (1, 2):
            raise EvalError("histeq یک یا دو ورودی می‌خواهد: "
                            "J = histeq(I, 64)")
        img = image("histeq", a[0])
        nlevels = pos_int("histeq", a[1], "شمار سطح‌ها") \
            if len(a) == 2 else 64
        lo, hi = float(img.min()), float(img.max())
        if hi == lo:
            return img.copy()
        mapping = cdf_map(img.ravel(), lo, hi, nlevels)
        return apply_map(img, lo, hi, mapping)

    def imadjust(it, a):
        if len(a) not in (1, 2, 3, 4):
            raise EvalError("imadjust یک تا چهار ورودی می‌خواهد: "
                            "J = imadjust(I, [low high], "
                            "[bottom top], gamma)")
        img = image("imadjust", a[0])
        lo_in, hi_in = float(img.min()), float(img.max())
        if len(a) >= 2:
            r = np.asarray(H["as_array"](a[1]), dtype=float).ravel()
            if r.size != 2 or not np.all(np.isfinite(r)) or r[0] >= r[1]:
                raise EvalError("imadjust: بازهٔ ورودی [low high] با "
                                "low<high است")
            lo_in, hi_in = float(r[0]), float(r[1])
        else:
            # MATLAB-style default: saturate the outer 1% tails.
            lo_in = float(np.percentile(img, 1))
            hi_in = float(np.percentile(img, 99))
            if hi_in <= lo_in:
                lo_in, hi_in = float(img.min()), float(img.max())
                if hi_in <= lo_in:
                    return img.copy()
        lo_out, hi_out = float(img.min()), float(img.max())
        if len(a) >= 3:
            r = np.asarray(H["as_array"](a[2]), dtype=float).ravel()
            if r.size != 2 or not np.all(np.isfinite(r)) or r[0] == r[1]:
                raise EvalError("imadjust: بازهٔ خروجی [bottom top] با "
                                "دو سر متفاوت است")
            lo_out, hi_out = float(r[0]), float(r[1])
        gamma = 1.0
        if len(a) == 4:
            gamma = float(H["scalar"](a[3]))
            if not np.isfinite(gamma) or gamma <= 0:
                raise EvalError("imadjust: gamma باید مثبت و متناهی باشد")
        t = np.clip((img - lo_in) / (hi_in - lo_in), 0, 1)
        return lo_out + (hi_out - lo_out) * t ** gamma

    def adapthisteq(it, a):
        if len(a) not in (1, 3, 5):
            raise EvalError("adapthisteq: J = adapthisteq(I, 'NumTiles', "
                            "[8 8], 'ClipLimit', 0.01)")
        img = image("adapthisteq", a[0])
        o = H["name_value"]("adapthisteq", list(a[1:]),
                            ["NumTiles", "ClipLimit", "NBins"]) \
            if len(a) > 1 else {}
        tiles_r = tiles_c = 8
        if "NumTiles" in o:
            t = np.asarray(H["as_array"](o["NumTiles"]),
                           dtype=float).ravel()
            if t.size not in (1, 2) or np.any(t != np.round(t)) \
                    or np.any(t < 1):
                raise EvalError("adapthisteq: NumTiles صحیح مثبت است")
            tiles_r, tiles_c = int(t[0]), int(t[-1])
        clip = 0.01
        if "ClipLimit" in o:
            clip = float(H["scalar"](o["ClipLimit"]))
            if not np.isfinite(clip) or not 0 < clip <= 1:
                raise EvalError("adapthisteq: ClipLimit میان 0 و 1 است")
        nbins = 256
        if "NBins" in o:
            nbins = pos_int("adapthisteq", o["NBins"], "NBins")
        lo, hi = float(img.min()), float(img.max())
        if hi == lo:
            return img.copy()
        h, w = img.shape
        tiles_r = min(tiles_r, h)
        tiles_c = min(tiles_c, w)
        # Tile boundaries and centres.
        rb = np.linspace(0, h, tiles_r + 1).round().astype(int)
        cb = np.linspace(0, w, tiles_c + 1).round().astype(int)
        mappings = []
        for ti in range(tiles_r):
            row_maps = []
            for tj in range(tiles_c):
                tile = img[rb[ti]:rb[ti + 1], cb[tj]:cb[tj + 1]]
                counts, _ = np.histogram(tile.ravel(), bins=nbins,
                                         range=(lo, hi))
                counts = counts.astype(float)
                # Clip and redistribute the excess uniformly (one
                # pass, as in the classic CLAHE formulation).
                limit = clip * tile.size
                excess = np.sum(np.maximum(counts - limit, 0))
                counts = np.minimum(counts, limit) + excess / nbins
                cdf = np.cumsum(counts)
                cdf /= cdf[-1]
                row_maps.append(lo + (hi - lo) * cdf)
            mappings.append(row_maps)
        # Bilinear blending of tile mappings by pixel position
        # relative to tile centres.
        r_centres = (rb[:-1] + rb[1:] - 1) / 2
        c_centres = (cb[:-1] + cb[1:] - 1) / 2

        def bracket(centres, pos):
            if len(centres) == 1 or pos <= centres[0]:
                return 0, 0, 0.0
            if pos >= centres[-1]:
                return len(centres) - 1, len(centres) - 1, 0.0
            k = int(np.searchsorted(centres, pos)) - 1
            frac = (pos - centres[k]) / (centres[k + 1] - centres[k])
            return k, k + 1, float(frac)

        out = np.empty_like(img)
        for r in range(h):
            ti0, ti1, fr = bracket(r_centres, r)
            for c in range(w):
                tj0, tj1, fc = bracket(c_centres, c)
                v = img[r, c]
                idx = min(nbins - 1,
                          max(0, int((v - lo) / (hi - lo) * nbins)))
                top = (mappings[ti0][tj0][idx] * (1 - fc)
                       + mappings[ti0][tj1][idx] * fc)
                bot = (mappings[ti1][tj0][idx] * (1 - fc)
                       + mappings[ti1][tj1][idx] * fc)
                out[r, c] = top * (1 - fr) + bot * fr
        return out

    def imhist(it, a):
        if len(a) not in (1, 2):
            raise EvalError("imhist یک یا دو ورودی می‌خواهد: "
                            "[counts, centers] = imhist(I, 256)")
        img = image("imhist", a[0])
        nbins = pos_int("imhist", a[1], "شمار سطل‌ها") \
            if len(a) == 2 else 256
        lo, hi = float(img.min()), float(img.max())
        if hi == lo:
            counts = np.zeros(nbins)
            counts[0] = img.size
            centers = np.full(nbins, lo)
            return multi_out(it, [counts.reshape(-1, 1),
                                  centers.reshape(-1, 1)])
        counts, edges = np.histogram(img.ravel(), bins=nbins,
                                     range=(lo, hi))
        centers = (edges[:-1] + edges[1:]) / 2
        return multi_out(it, [counts.astype(float).reshape(-1, 1),
                              centers.reshape(-1, 1)])

    cat = "پردازش تصویر"
    return {
        "histeq": (
            histeq,
            "J = histeq(I, n)\n"
            "یکسان‌سازی هیستوگرام تصویر خاکستری با n سطح (پیش‌فرض 64): "
            "شدت‌ها از تابع توزیع تجمعی می‌گذرند تا هیستوگرام خروجی "
            "تقریباً تخت شود و کنتراست در ناحیه‌های پرجمعیت باز شود؛ "
            "خروجی در همان بازهٔ کمینه تا بیشینهٔ ورودی است.\n"
            "مثال: J = histeq([0 0 50 100; 0 50 50 100])",
            (-1, 1), cat),
        "imadjust": (
            imadjust,
            "J = imadjust(I, [low high], [bottom top], gamma)\n"
            "کشش کنتراست: بازهٔ ورودی [low high] روی [bottom top] "
            "نگاشته و بیرون آن اشباع می‌شود و gamma منحنی نگاشت را خم "
            "می‌کند (بزرگ‌تر از 1 تیره‌تر). بی‌بازهٔ ورودی، 1 درصد "
            "دم‌های هیستوگرام اشباع می‌شود چنان‌که متلب.\n"
            "مثال: J = imadjust([0 50 100], [0 100], [0 255])",
            (-1, 1), cat),
        "adapthisteq": (
            adapthisteq,
            "J = adapthisteq(I, 'NumTiles', [8 8], 'ClipLimit', 0.01)\n"
            "یکسان‌سازی تطبیقی محدودشدهٔ کنتراست (CLAHE): تصویر به "
            "کاشی‌ها بریده، هیستوگرام هر کاشی در ClipLimit بریده و "
            "پخش می‌شود و نگاشت‌ها با درون‌یابی دوخطی آمیخته می‌شوند؛ "
            "جزئیات محلی باز می‌شود بی‌آنکه نویز ناحیه‌های تخت منفجر "
            "شود.\n"
            "مثال: J = adapthisteq([0 10 20 30; 40 50 60 70; 80 90 100 110; 120 130 140 150], 'NumTiles', [2 2])",
            (-1, 1), cat),
        "imhist": (
            imhist,
            "[counts, centers] = imhist(I, n)\n"
            "هیستوگرام تصویر خاکستری در n سطل (پیش‌فرض 256) روی بازهٔ "
            "کمینه تا بیشینهٔ شدت‌ها؛ counts شمار پیکسل هر سطل و "
            "centers مرکز سطل‌هاست و مجموع counts شمار پیکسل‌هاست.\n"
            "مثال: [counts, centers] = imhist([0 0 1 1], 2)",
            (-1, 2), cat),
    }
