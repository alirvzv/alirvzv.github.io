"""Phase 342: Gaussian filter, median filter, unsharp sharpening.

imfilter/fspecial/imgradient (core + phase 178) give raw kernels.
This phase adds the three ready-made filters: imgaussfilt
(separable Gaussian with MATLAB padding options), medfilt2
(sliding median, the salt-and-pepper killer) and imsharpen
(unsharp masking with radius/amount/threshold).

J = imgaussfilt(I, sigma)  |  imgaussfilt(I, [sr sc], 'Padding', 'symmetric')
J = medfilt2(I, [3 3], 'symmetric')
J = imsharpen(I, 'Radius', 1, 'Amount', 0.8, 'Threshold', 0)
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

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

    def pad_image(name, img, pr, pc, padding):
        if isinstance(padding, float):
            return np.pad(img, ((pr, pr), (pc, pc)),
                          constant_values=padding)
        mode = {"replicate": "edge", "symmetric": "reflect",
                "circular": "wrap", "zeros": "constant"}[padding]
        return np.pad(img, ((pr, pr), (pc, pc)), mode=mode)

    def padding_of(name, v, allowed):
        if v is None:
            return allowed[0]
        t = H["text_of"](v)
        if t is not None:
            m = t.strip().lower()
            if m not in allowed:
                raise EvalError(f"{name}: پد یکی از "
                                + " و ".join(f"'{x}'" for x in allowed)
                                + " است")
            return m
        x = float(H["scalar"](v))
        if not np.isfinite(x):
            raise EvalError(f"{name}: مقدار پد باید متناهی باشد")
        return x

    def gauss_kernel(sigma, size):
        x = np.arange(size) - (size - 1) / 2
        k = np.exp(-(x ** 2) / (2 * sigma ** 2))
        return k / k.sum()

    def correlate_sep(img, kr, kc, padding, name):
        pr, pc = len(kr) // 2, len(kc) // 2
        P = pad_image(name, img, pr, pc, padding)
        # Rows then columns, via stride-free explicit accumulation
        # (kernel sizes here are small).
        tmp = np.zeros((img.shape[0], P.shape[1]))
        for i, w in enumerate(kr):
            tmp += w * P[i:i + img.shape[0], :]
        out = np.zeros(img.shape)
        for j, w in enumerate(kc):
            out += w * tmp[:, j:j + img.shape[1]]
        return out

    def imgaussfilt(it, a):
        if len(a) not in (2, 4, 6):
            raise EvalError("imgaussfilt دو تا شش ورودی می‌خواهد: "
                            "J = imgaussfilt(I, sigma, 'Padding', "
                            "'replicate', 'FilterSize', 5)")
        img = image("imgaussfilt", a[0])
        if H["text_of"](a[1]) is not None:
            raise EvalError("imgaussfilt: sigma باید عدد باشد")
        spec = np.asarray(H["as_array"](a[1]), dtype=float).ravel()
        if spec.size not in (1, 2) or not np.all(np.isfinite(spec)) \
                or np.any(spec <= 0):
            raise EvalError("imgaussfilt: sigma اسکالر مثبت یا "
                            "[sigmaRow sigmaCol] است")
        sr = float(spec[0])
        sc = float(spec[-1])
        o = H["name_value"]("imgaussfilt", list(a[2:]),
                            ["Padding", "FilterSize"]) if len(a) > 2 else {}
        padding = padding_of("imgaussfilt", o.get("Padding"),
                             ["replicate", "symmetric", "circular"])
        if "FilterSize" in o:
            fs = np.asarray(H["as_array"](o["FilterSize"]),
                            dtype=float).ravel()
            if fs.size not in (1, 2) or np.any(fs != np.round(fs)) \
                    or np.any(fs < 1) or np.any(fs % 2 == 0):
                raise EvalError("imgaussfilt: FilterSize صحیح فرد مثبت است")
            size_r, size_c = int(fs[0]), int(fs[-1])
        else:
            # MATLAB: ceil(2*sigma)*2+1 per dimension.
            size_r = int(math.ceil(2 * sr)) * 2 + 1
            size_c = int(math.ceil(2 * sc)) * 2 + 1
        return correlate_sep(img, gauss_kernel(sr, size_r),
                             gauss_kernel(sc, size_c), padding,
                             "imgaussfilt")

    def medfilt2(it, a):
        if len(a) not in (1, 2, 3):
            raise EvalError("medfilt2 یک تا سه ورودی می‌خواهد: "
                            "J = medfilt2(I, [3 3], 'symmetric')")
        img = image("medfilt2", a[0])
        mh = mw = 3
        if len(a) >= 2:
            spec = np.asarray(H["as_array"](a[1]), dtype=float).ravel()
            if spec.size not in (1, 2) or np.any(spec != np.round(spec)) \
                    or np.any(spec < 1) or np.any(spec % 2 == 0):
                raise EvalError("medfilt2: اندازهٔ همسایگی صحیح فرد مثبت "
                                "است، مانند [3 3]")
            mh, mw = int(spec[0]), int(spec[-1])
        padding = padding_of("medfilt2", a[2] if len(a) == 3 else None,
                             ["zeros", "symmetric", "replicate"])
        pr, pc = mh // 2, mw // 2
        P = pad_image("medfilt2", img, pr, pc, padding)
        h, w = img.shape
        windows = np.lib.stride_tricks.sliding_window_view(P, (mh, mw))
        return np.median(windows.reshape(h, w, mh * mw), axis=2)

    def imsharpen(it, a):
        if len(a) not in (1, 3, 5, 7):
            raise EvalError("imsharpen: J = imsharpen(I, 'Radius', 1, "
                            "'Amount', 0.8, 'Threshold', 0)")
        img = image("imsharpen", a[0])
        o = H["name_value"]("imsharpen", list(a[1:]),
                            ["Radius", "Amount", "Threshold"]) \
            if len(a) > 1 else {}

        def opt(key, default):
            if key not in o:
                return default
            x = float(H["scalar"](o[key]))
            if not np.isfinite(x):
                raise EvalError(f"imsharpen: {key} باید متناهی باشد")
            return x

        radius = opt("Radius", 1.0)
        amount = opt("Amount", 0.8)
        threshold = opt("Threshold", 0.0)
        if radius <= 0:
            raise EvalError("imsharpen: Radius باید مثبت باشد")
        if amount < 0:
            raise EvalError("imsharpen: Amount نباید منفی باشد")
        if threshold < 0:
            raise EvalError("imsharpen: Threshold نباید منفی باشد")
        size = int(math.ceil(2 * radius)) * 2 + 1
        k = gauss_kernel(radius, size)
        blur = correlate_sep(img, k, k, "replicate", "imsharpen")
        detail = img - blur
        if threshold > 0:
            detail = np.where(np.abs(detail) > threshold, detail, 0.0)
        return img + amount * detail

    cat = "پردازش تصویر"
    return {
        "imgaussfilt": (
            imgaussfilt,
            "J = imgaussfilt(I, sigma)  یا  imgaussfilt(I, [sr sc], 'Padding', 'symmetric', 'FilterSize', 5)\n"
            "پالایش گاوسی جدایی‌پذیر تصویر خاکستری با انحراف معیار sigma "
            "(یا جدا برای سطر و ستون)؛ اندازهٔ هسته پیش‌فرض "
            "ceil(2*sigma)*2+1 و پد پیش‌فرض 'replicate' است و "
            "'symmetric' و 'circular' و مقدار عددی هم می‌شود. تصویر "
            "ثابت دقیقاً ثابت می‌ماند.\n"
            "مثال: J = imgaussfilt([0 0 0; 0 100 0; 0 0 0], 1)",
            (-1, 1), cat),
        "medfilt2": (
            medfilt2,
            "J = medfilt2(I, [3 3], 'symmetric')\n"
            "پالایش میانهٔ دوبعدی با همسایگی [m n] (پیش‌فرض [3 3])؛ "
            "نویز نمک‌وفلفل را برمی‌دارد و لبه‌ها را نگه می‌دارد. پد "
            "پیش‌فرض 'zeros' چنان‌که متلب است و 'symmetric' و "
            "'replicate' هم می‌شود.\n"
            "مثال: J = medfilt2([1 1 1; 1 99 1; 1 1 1], [3 3], 'replicate')",
            (-1, 1), cat),
        "imsharpen": (
            imsharpen,
            "J = imsharpen(I, 'Radius', 1, 'Amount', 0.8, 'Threshold', 0)\n"
            "تیزکردن با ماسک غیرتیز: J = I + Amount*(I - blur) که blur "
            "پالایش گاوسی با انحراف معیار Radius است؛ Threshold (در "
            "واحد شدت تصویر) جزئیات کوچک‌تر از آن را دست‌نخورده "
            "می‌گذارد تا نویز تقویت نشود.\n"
            "مثال: J = imsharpen([0 0 100 100; 0 0 100 100], 'Amount', 1)",
            (-1, 1), cat),
    }
