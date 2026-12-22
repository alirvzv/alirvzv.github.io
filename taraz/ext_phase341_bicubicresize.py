"""Phase 341: bicubic and Lanczos image resizing.

imresize (phase 177) offers nearest/bilinear.  This phase adds the
two high-quality kernels MATLAB users reach for: Keys bicubic
(Catmull-Rom, a = -0.5, the 'bicubic' of imresize) and Lanczos-3,
both separable with proper anti-aliasing on downscale (the kernel
is widened by 1/scale and renormalised, as in MATLAB's
'Antialiasing' option) and edge replication.

J = bicubicresize(I, scale)  |  bicubicresize(I, [rows cols])
J = lanczosresize(I, scale, 'Antialiasing', false)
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

    def kernel_bicubic(x):
        a = -0.5
        ax = np.abs(x)
        out = np.zeros_like(ax)
        m1 = ax <= 1
        out[m1] = (a + 2) * ax[m1] ** 3 - (a + 3) * ax[m1] ** 2 + 1
        m2 = (ax > 1) & (ax < 2)
        out[m2] = (a * ax[m2] ** 3 - 5 * a * ax[m2] ** 2
                   + 8 * a * ax[m2] - 4 * a)
        return out

    def kernel_lanczos(x):
        a = 3.0
        out = np.zeros_like(x)
        m = np.abs(x) < a
        xm = x[m]
        # sinc(x) * sinc(x/a), with sinc(0)=1.
        out[m] = np.sinc(xm) * np.sinc(xm / a)
        return out

    KERNELS = {"bicubic": (kernel_bicubic, 2.0),
               "lanczos": (kernel_lanczos, 3.0)}

    def weights_matrix(in_n, out_n, kernel, support, antialias):
        """Row i: weights over input samples for output sample i,
        pixel-centre mapping, edge replication by folding."""
        scale = out_n / in_n
        widen = 1.0 / scale if (antialias and scale < 1) else 1.0
        radius = support * widen
        W = np.zeros((out_n, in_n))
        for i in range(out_n):
            centre = (i + 0.5) / scale - 0.5
            lo = int(math.ceil(centre - radius))
            hi = int(math.floor(centre + radius))
            idx = np.arange(lo, hi + 1)
            w = kernel((idx - centre) / widen)
            if widen != 1.0:
                w = w / widen
            clipped = np.clip(idx, 0, in_n - 1)
            np.add.at(W[i], clipped, w)
            total = W[i].sum()
            if total != 0:
                W[i] /= total
        return W

    def make_resize(fname, kind):
        kernel, support = KERNELS[kind]

        def resize(it, a):
            if len(a) not in (2, 4):
                raise EvalError(
                    f"{fname} دو یا چهار ورودی می‌خواهد: "
                    f"J = {fname}(I, 2) یا {fname}(I, [64 64], "
                    "'Antialiasing', false)")
            img = image(fname, a[0])
            antialias = True
            if len(a) == 4:
                o = H["name_value"](fname, list(a[2:]),
                                    ["Antialiasing"])
                v = o["Antialiasing"]
                t = H["text_of"](v)
                if t is not None:
                    if t.strip().lower() in ("true", "on", "yes"):
                        antialias = True
                    elif t.strip().lower() in ("false", "off", "no"):
                        antialias = False
                    else:
                        raise EvalError(f"{fname}: Antialiasing باید "
                                        "true یا false باشد")
                else:
                    antialias = H["scalar"](v) != 0
            if H["text_of"](a[1]) is not None:
                raise EvalError(f"{fname}: مقیاس باید عدد باشد، نه رشته")
            spec = np.asarray(H["as_array"](a[1]), dtype=float)
            h, w = img.shape
            if spec.size == 1:
                scale = float(spec.ravel()[0])
                if not np.isfinite(scale) or scale <= 0:
                    raise EvalError(f"{fname}: مقیاس باید مثبت و متناهی باشد")
                out_h = max(1, int(round(h * scale)))
                out_w = max(1, int(round(w * scale)))
            elif spec.size == 2:
                dims = spec.ravel()
                if np.any(dims != np.round(dims)) or np.any(dims < 1) \
                        or not np.all(np.isfinite(dims)):
                    raise EvalError(f"{fname}: ابعاد خروجی صحیح مثبت است")
                out_h, out_w = int(dims[0]), int(dims[1])
            else:
                raise EvalError(f"{fname}: مقیاس عدد مثبت یا "
                                "[سطر ستون] است")
            Wr = weights_matrix(h, out_h, kernel, support, antialias)
            Wc = weights_matrix(w, out_w, kernel, support, antialias)
            return Wr @ img @ Wc.T

        return resize

    cat = "پردازش تصویر"
    return {
        "bicubicresize": (
            make_resize("bicubicresize", "bicubic"),
            "J = bicubicresize(I, scale)  یا  bicubicresize(I, [rows cols], 'Antialiasing', false)\n"
            "تغییر اندازهٔ تصویر خاکستری با هستهٔ دومکعبی Keys "
            "(Catmull-Rom) جدایی‌پذیر و نگاشت مرکز پیکسل؛ در کوچک‌سازی "
            "هسته پهن می‌شود (ضدپلکانی، پیش‌فرض روشن) و لبه‌ها تکرار "
            "می‌شوند. تصویر ثابت دقیقاً ثابت می‌ماند و مقیاس 1 همانی "
            "است.\n"
            "مثال: J = bicubicresize([0 10; 20 30], 2)",
            (-1, 1), cat),
        "lanczosresize": (
            make_resize("lanczosresize", "lanczos"),
            "J = lanczosresize(I, scale)  یا  lanczosresize(I, [rows cols])\n"
            "تغییر اندازهٔ تصویر خاکستری با هستهٔ Lanczos-3 جدایی‌پذیر؛ "
            "در کوچک‌سازی ضدپلکانی با پهن‌کردن هسته (گزینهٔ "
            "'Antialiasing') و لبه‌ها تکرار می‌شوند. از دومکعبی تیزتر "
            "است و حلقه‌زنی خفیفی کنار لبه‌های تند دارد.\n"
            "مثال: J = lanczosresize([0 10; 20 30], 2)",
            (-1, 1), cat),
    }
