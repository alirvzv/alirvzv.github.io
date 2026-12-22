"""Phase 220: xcorr (cross-correlation) and conv2 (2-D convolution)."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    multi_out = H["multi_out"]

    def err(msg):
        raise EvalError(msg)

    def numeric(name, v, what):
        if text_of(v) is not None:
            err(f"{name}: {what} عددی است، نه رشته")
        a = as_array(v)
        if not isinstance(a, np.ndarray) or a.ndim != 2:
            err(f"{name}: {what} ماتریس عددی دوبعدی است")
        if not np.all(np.isfinite(a)):
            err(f"{name}: {what} باید متناهی باشد (NaN و Inf نه)")
        return a

    def vec(name, v, what):
        a = numeric(name, v, what)
        if a.size == 0 or min(a.shape) != 1:
            err(f"{name}: {what} بردار ناتهی است")
        return a

    def xcorr(it, a):
        if not a or len(a) > 4:
            err("xcorr یک تا چهار ورودی می‌خواهد: "
                "[c, lags] = xcorr(x, y, maxlag, 'coeff')")
        xa = vec("xcorr", a[0], "x")
        x_is_row = xa.shape[0] == 1 and xa.shape[1] > 1
        x = xa.ravel()
        rest = list(a[1:])
        y = x
        if rest and text_of(rest[0]) is None:
            ya = as_array(rest[0])
            if isinstance(ya, np.ndarray) and ya.size != 1:
                y = vec("xcorr", rest.pop(0), "y").ravel()
        maxlag = None
        scale = "none"
        for opt in rest:
            t = text_of(opt)
            if t is not None:
                t = t.strip().lower()
                if t not in ("none", "biased", "unbiased",
                             "coeff"):
                    err("xcorr: مقیاس یکی از 'none' و 'biased' و "
                        "'unbiased' و 'coeff' است")
                scale = t
            else:
                va = numeric("xcorr", opt, "maxlag")
                if va.size != 1:
                    err("xcorr: maxlag اسکالر است")
                v = float(va.ravel()[0].real)
                if v != int(v) or v < 0:
                    err("xcorr: maxlag عدد صحیح نامنفی است")
                maxlag = int(v)
        nx, ny = len(x), len(y)
        full_lag = max(nx, ny) - 1
        if maxlag is None:
            maxlag = full_lag
        # c(lag) = sum_n x(n+lag) * conj(y(n)), MATLAB convention:
        # positive lag means x is delayed relative to y.
        lags = np.arange(-maxlag, maxlag + 1)
        c = np.zeros(len(lags), dtype=complex)
        for i, lag in enumerate(lags):
            if lag >= 0:
                xs = x[lag:lag + ny] if lag < nx else x[0:0]
                ys = y[:len(xs)]
            else:
                ys = y[-lag:-lag + nx] if -lag < ny else y[0:0]
                xs = x[:len(ys)]
            if len(xs):
                c[i] = np.sum(xs * np.conj(ys))
        if scale == "biased":
            c = c / max(nx, ny)
        elif scale == "unbiased":
            counts = np.array(
                [min(nx, ny - lag) if lag >= 0
                 else min(ny, nx + lag) for lag in lags],
                dtype=float)
            counts = np.maximum(counts, 0)
            c = np.where(counts > 0, c / np.maximum(counts, 1), 0)
        elif scale == "coeff":
            denom = math_sqrt(np.sum(np.abs(x) ** 2)
                              * np.sum(np.abs(y) ** 2))
            if denom == 0:
                err("xcorr: با 'coeff' هیچ‌یک از x و y بردار صفر "
                    "نیست")
            c = c / denom
        if not np.iscomplexobj(x) and not np.iscomplexobj(y):
            c = c.real
        if x_is_row:
            return multi_out(it, [c.reshape(1, -1),
                                  lags.astype(float).reshape(1, -1)])
        return multi_out(it, [c.reshape(-1, 1),
                              lags.astype(float).reshape(-1, 1)])

    def math_sqrt(v):
        return float(np.sqrt(v))

    def conv2(it, a):
        if len(a) not in (2, 3, 4):
            err("conv2 دو تا چهار ورودی می‌خواهد: "
                "C = conv2(A, B, 'same') یا conv2(hcol, hrow, A)")
        shape = "full"
        args = list(a)
        if text_of(args[-1]) is not None:
            shape = text_of(args.pop()).strip().lower()
            if shape not in ("full", "same", "valid"):
                err("conv2: شکل یکی از 'full' و 'same' و 'valid' "
                    "است")
        if len(args) == 2:
            A = numeric("conv2", args[0], "A")
            B = numeric("conv2", args[1], "B")
            if A.size == 0 or B.size == 0:
                err("conv2: A و B ناتهی‌اند")
        elif len(args) == 3:
            hcol = vec("conv2", args[0], "hcol").ravel()
            hrow = vec("conv2", args[1], "hrow").ravel()
            A = numeric("conv2", args[2], "A")
            if A.size == 0:
                err("conv2: A ناتهی است")
            B = np.outer(hcol, hrow)
        else:
            err("conv2 دو تا چهار ورودی می‌خواهد: "
                "C = conv2(A, B, 'same') یا conv2(hcol, hrow, A)")
        from scipy.signal import convolve2d
        if shape == "valid" and (B.shape[0] > A.shape[0]
                                 or B.shape[1] > A.shape[1]):
            err("conv2: در شکل 'valid' هسته B نباید از A بزرگ‌تر "
                "باشد")
        C = convolve2d(A, B, mode=shape)
        return C

    cat = "سیگنال و FFT"
    return {
        "xcorr": (xcorr,
                  "[c, lags] = xcorr(x, y)  یا  xcorr(x, y, "
                  "maxlag, 'coeff')\n"
                  "همبستگی متقابل دو بردار: c در تأخیر lag برابر "
                  "مجموع x(n+lag)*conj(y(n)) است، پس قله در lag "
                  "مثبت یعنی x نسبت به y دیرتر آمده است. بی y "
                  "خودهمبستگی x است. maxlag بیشترین قدرمطلق تأخیر "
                  "و مقیاس یکی از 'none' (پیش‌فرض) و 'biased' "
                  "(تقسیم بر طول بزرگ‌تر) و 'unbiased' (تقسیم بر "
                  "شمار جمله‌های هر تأخیر) و 'coeff' (نرمال‌سازی "
                  "که خودهمبستگی در صفر را 1 می‌کند) است. جهت "
                  "خروجی از جهت x پیروی می‌کند.\n"
                  "مثال: [c, lags] = xcorr([1; 2; 3], [0; 1; 0])",
                  (-1, 2), cat),
        "conv2": (conv2,
                  "C = conv2(A, B)  یا  conv2(A, B, 'same')  یا  "
                  "conv2(hcol, hrow, A)\n"
                  "کانولوشن دوبعدی A و B: 'full' (پیش‌فرض) اندازهٔ "
                  "[size(A)+size(B)-1]، 'same' بخش مرکزی هم‌اندازهٔ "
                  "A و 'valid' فقط جاهایی که هسته کامل درون A است. "
                  "فرم سه‌ورودی هستهٔ جداشدنی hcol*hrow را روی A "
                  "می‌نشاند. ورودی مختلط هم پذیرفته است.\n"
                  "مثال: C = conv2([1 2; 3 4], [1 0; 0 -1], "
                  "'same')",
                  (-1, 1), cat),
    }
