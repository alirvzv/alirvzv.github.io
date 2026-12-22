"""Phase 178: fspecial, imgradient, otsuthresh.

fspecial builds the standard correlation kernels (average,
gaussian, sobel, prewitt, laplacian, log, disk, unsharp).
imgradient returns gradient magnitude/direction with Sobel,
Prewitt or central differences on edge-replicated padding.
otsuthresh is Otsu's between-class-variance threshold, on a
histogram-count vector (MATLAB form) or a grayscale image.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]

    def image(name, v):
        arr = H["as_array"](v)
        if isinstance(arr, str) or arr.ndim != 2 or arr.size == 0:
            raise EvalError(
                f"{name}: تصویر خاکستری دوبعدی ناتهی می‌خواهد")
        if np.iscomplexobj(arr) or not np.all(np.isfinite(arr)):
            raise EvalError(f"{name}: تصویر حقیقی و متناهی است")
        return np.asarray(arr, dtype=float)

    def size_arg(name, v, default):
        if v is None:
            return default
        arr = H["as_array"](v)
        if isinstance(arr, str) or arr.size not in (1, 2) \
                or np.any(arr != np.round(arr)) or np.any(arr < 1):
            raise EvalError(
                f"{name}: اندازه صحیح مثبت یا [سطر ستون] است")
        if arr.size == 1:
            n = int(arr.ravel()[0])
            return n, n
        return int(arr.ravel()[0]), int(arr.ravel()[1])

    def fspecial(it, a):
        if not a or text_of(a[0]) is None:
            raise EvalError(
                "fspecial نام هسته می‌خواهد: "
                "h = fspecial('gaussian', 5, 1)")
        kind = text_of(a[0]).strip().lower()
        rest = a[1:]
        if kind == "sobel":
            if rest:
                raise EvalError("fspecial('sobel') ورودی دیگر ندارد")
            return np.array([[1, 2, 1], [0, 0, 0],
                             [-1, -2, -1]], dtype=float)
        if kind == "prewitt":
            if rest:
                raise EvalError(
                    "fspecial('prewitt') ورودی دیگر ندارد")
            return np.array([[1, 1, 1], [0, 0, 0],
                             [-1, -1, -1]], dtype=float)
        if kind == "average":
            if len(rest) > 1:
                raise EvalError(
                    "fspecial('average', [m n]) یک اندازه می‌خواهد")
            m, n = size_arg("fspecial", rest[0] if rest else None,
                            (3, 3))
            return np.ones((m, n)) / (m * n)
        if kind == "gaussian":
            if len(rest) > 2:
                raise EvalError(
                    "fspecial('gaussian', size, sigma)")
            m, n = size_arg("fspecial", rest[0] if rest else None,
                            (3, 3))
            sigma = float(H["scalar"](rest[1])) \
                if len(rest) == 2 else 0.5
            if not sigma > 0:
                raise EvalError("fspecial: sigma باید مثبت باشد")
            y, x = np.mgrid[-(m // 2):m - m // 2,
                            -(n // 2):n - n // 2]
            h = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
            h[h < np.finfo(float).eps * h.max()] = 0
            return h / h.sum()
        if kind == "laplacian":
            if len(rest) > 1:
                raise EvalError("fspecial('laplacian', alpha)")
            alpha = float(H["scalar"](rest[0])) if rest else 0.2
            if not 0 <= alpha <= 1:
                raise EvalError(
                    "fspecial: alpha میان 0 و 1 است")
            return np.array(
                [[alpha, 1 - alpha, alpha],
                 [1 - alpha, -4, 1 - alpha],
                 [alpha, 1 - alpha, alpha]]) / (alpha + 1)
        if kind == "log":
            if len(rest) > 2:
                raise EvalError("fspecial('log', size, sigma)")
            m, n = size_arg("fspecial", rest[0] if rest else None,
                            (5, 5))
            sigma = float(H["scalar"](rest[1])) \
                if len(rest) == 2 else 0.5
            if not sigma > 0:
                raise EvalError("fspecial: sigma باید مثبت باشد")
            y, x = np.mgrid[-(m // 2):m - m // 2,
                            -(n // 2):n - n // 2]
            r2 = x ** 2 + y ** 2
            h = (r2 - 2 * sigma ** 2) / (2 * np.pi * sigma ** 6) \
                * np.exp(-r2 / (2 * sigma ** 2))
            return h - h.mean()
        if kind == "disk":
            if len(rest) > 1:
                raise EvalError("fspecial('disk', radius)")
            radius = float(H["scalar"](rest[0])) if rest else 5.0
            if not radius > 0:
                raise EvalError("fspecial: شعاع باید مثبت باشد")
            r = int(np.ceil(radius))
            y, x = np.mgrid[-r:r + 1, -r:r + 1]
            h = (x ** 2 + y ** 2 <= radius ** 2).astype(float)
            return h / h.sum()
        if kind == "unsharp":
            if len(rest) > 1:
                raise EvalError("fspecial('unsharp', alpha)")
            alpha = float(H["scalar"](rest[0])) if rest else 0.2
            if not 0 < alpha < 1:
                raise EvalError(
                    "fspecial: alpha میان 0 و 1 است")
            return np.array(
                [[-alpha, alpha - 1, -alpha],
                 [alpha - 1, alpha + 5, alpha - 1],
                 [-alpha, alpha - 1, -alpha]]) / (alpha + 1)
        raise EvalError(
            f"fspecial: هستهٔ '{kind}' شناخته نیست؛ average و "
            "gaussian و sobel و prewitt و laplacian و log و disk "
            "و unsharp هست")

    def correlate(img, kernel):
        kh, kw = kernel.shape
        padded = np.pad(img, ((kh // 2, kh - 1 - kh // 2),
                              (kw // 2, kw - 1 - kw // 2)),
                        mode="edge")
        out = np.zeros_like(img)
        for i in range(kh):
            for j in range(kw):
                out += kernel[i, j] * padded[i:i + img.shape[0],
                                              j:j + img.shape[1]]
        return out

    def imgradient(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "imgradient یک یا دو ورودی می‌خواهد: "
                "[Gmag, Gdir] = imgradient(I, 'sobel')")
        img = image("imgradient", a[0])
        method = "sobel"
        if len(a) == 2:
            m = text_of(a[1])
            if m is None or m.strip().lower() not in (
                    "sobel", "prewitt", "centraldiff"):
                raise EvalError(
                    "imgradient: روش sobel یا prewitt یا "
                    "centraldiff است")
            method = m.strip().lower()
        if method == "centraldiff":
            grow, gx = np.gradient(img)
            gy = -grow  # derivative wrt y-up, as Sobel path
        else:
            hy = fspecial(it, [method])
            hx = -hy.T
            gx = correlate(img, hx)
            gy = correlate(img, hy)
        gmag = np.hypot(gx, gy)
        # Direction in degrees, MATLAB convention: angle of the
        # gradient measured counter-clockwise from +x, y up.
        gdir = np.degrees(np.arctan2(gy, gx))
        return H["multi_out"](it, [gmag, gdir])

    def otsuthresh(it, a):
        if len(a) != 1:
            raise EvalError(
                "otsuthresh یک ورودی می‌خواهد: "
                "level = otsuthresh(counts)")
        arr = H["as_array"](a[0])
        if isinstance(arr, str) or arr.ndim != 2 or arr.size == 0:
            raise EvalError(
                "otsuthresh: بردار شمارش هیستوگرام یا تصویر "
                "خاکستری می‌خواهد")
        if np.iscomplexobj(arr) or not np.all(np.isfinite(arr)):
            raise EvalError("otsuthresh: ورودی حقیقی و متناهی است")
        if min(arr.shape) == 1:
            counts = arr.ravel().astype(float)
            if np.any(counts < 0) or counts.sum() == 0:
                raise EvalError(
                    "otsuthresh: شمارش‌ها نامنفی و مجموعشان "
                    "مثبت است")
        else:
            img = image("otsuthresh", a[0])
            lo, hi = img.min(), img.max()
            if hi == lo:
                return H["multi_out"](
                    it, [np.array([[0.0]]), np.array([[0.0]])])
            counts, _ = np.histogram(
                img, bins=256, range=(float(lo), float(hi)))
            counts = counts.astype(float)
        p = counts / counts.sum()
        omega = np.cumsum(p)
        levels = np.arange(len(counts), dtype=float)
        mu = np.cumsum(p * levels)
        mu_total = mu[-1]
        denom = omega * (1 - omega)
        valid = denom > 0
        if not np.any(valid):
            return H["multi_out"](
                it, [np.array([[0.0]]), np.array([[0.0]])])
        between = np.zeros_like(p)
        between[valid] = (mu_total * omega[valid] - mu[valid]) ** 2 \
            / denom[valid]
        idx = int(np.argmax(between))
        level = idx / (len(counts) - 1) if len(counts) > 1 else 0.0
        total_var = np.sum(p * (levels - mu_total) ** 2)
        effectiveness = between[idx] / total_var \
            if total_var > 0 else 0.0
        return H["multi_out"](
            it, [np.array([[level]]),
                 np.array([[float(effectiveness)]])])

    cat = "پردازش تصویر"
    return {
        "fspecial": (fspecial,
                     "h = fspecial('gaussian', 5, 1)  یا  fspecial('sobel')\n"
                     "هستهٔ همبستگی آماده می‌سازد: average و gaussian و sobel و prewitt و laplacian و log و disk و unsharp، با اندازه و پارامتر هر یک.\n"
                     "مثال: h = fspecial('average', 3)",
                     (-1, 1), cat),
        "imgradient": (imgradient,
                       "[Gmag, Gdir] = imgradient(I, 'sobel')\n"
                       "بزرگی و جهت (درجه) گرادیان تصویر خاکستری را با sobel (پیش‌فرض) یا prewitt یا centraldiff می‌دهد؛ لبه‌ها با تکرار پیکسل مرزی پر می‌شوند.\n"
                       "مثال: [Gmag, Gdir] = imgradient([0 0 10; 0 0 10; 0 0 10])",
                       (-1, 2), cat),
        "otsuthresh": (otsuthresh,
                       "[level, effectiveness] = otsuthresh(counts)\n"
                       "آستانهٔ اوتسو را از بردار شمارش هیستوگرام (یا مستقیم از تصویر خاکستری) با بیشینه‌کردن واریانس بین‌رده‌ای می‌یابد؛ level میان 0 و 1 و effectiveness سهم واریانس توضیح‌داده‌شده است.\n"
                       "مثال: level = otsuthresh([10 0 0 10])",
                       (1, 2), cat),
    }
