"""Phase 306: xcov, hilbert, envelope.

xcorr exists (phase 220) but keeps the means; xcov is the
covariance version (means removed). hilbert builds the
analytic signal by FFT (negative frequencies zeroed, positive
doubled) and envelope is its magnitude -- the standard route
to instantaneous amplitude of a narrowband signal.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    multi_out = H["multi_out"]

    def err(msg):
        raise EvalError(msg)

    def vec(name, v, what):
        if text_of(v) is not None:
            err(f"{name}: {what} عددی است، نه رشته")
        a = as_array(v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.size == 0 or min(a.shape) != 1:
            err(f"{name}: {what} بردار ناتهی است")
        if not np.all(np.isfinite(a)):
            err(f"{name}: {what} باید متناهی باشد")
        return a

    def xcov(it, a):
        if not a or len(a) > 4:
            err("xcov یک تا چهار ورودی می‌خواهد: "
                "[c, lags] = xcov(x, y, maxlag, 'coeff')")
        xa = vec("xcov", a[0], "x")
        row = xa.shape[0] == 1 and xa.shape[1] > 1
        x = xa.ravel().astype(complex) \
            if np.iscomplexobj(xa) else xa.ravel().astype(float)
        rest = list(a[1:])
        y = x
        if rest and text_of(rest[0]) is None:
            ya = as_array(rest[0])
            if isinstance(ya, np.ndarray) and ya.size != 1:
                y = vec("xcov", rest.pop(0), "y").ravel()
                y = y.astype(complex) if np.iscomplexobj(y) \
                    else y.astype(float)
        maxlag, scale = None, "none"
        for opt in rest:
            t = text_of(opt)
            if t is not None:
                t = t.strip().lower()
                if t not in ("none", "biased", "unbiased",
                             "coeff"):
                    err("xcov: مقیاس یکی از 'none' و 'biased' و "
                        "'unbiased' و 'coeff' است")
                scale = t
            else:
                va = vec("xcov", opt, "maxlag")
                if va.size != 1:
                    err("xcov: maxlag اسکالر است")
                v = float(np.real(va.ravel()[0]))
                if v != int(v) or v < 0:
                    err("xcov: maxlag عدد صحیح نامنفی است")
                maxlag = int(v)
        # Covariance: remove each mean first (that is the whole
        # difference from xcorr).
        x = x - np.mean(x)
        y = y - np.mean(y)
        n, m = len(x), len(y)
        if maxlag is None:
            maxlag = max(n, m) - 1
        maxlag = min(maxlag, max(n, m) - 1) \
            if max(n, m) > 1 else 0
        # c(lag) = sum_n x(n+lag) * conj(y(n)), lag = -maxlag..
        full = np.correlate(x, y, mode="full")
        # np.correlate(x, y)[k] = sum x(n+k-(m-1)) conj(y(n))
        center = m - 1
        lags = np.arange(-maxlag, maxlag + 1)
        c = np.array([full[center + lag]
                      if 0 <= center + lag < len(full) else 0.0
                      for lag in lags],
                     dtype=full.dtype)
        if scale == "biased":
            c = c / max(n, m)
        elif scale == "unbiased":
            # overlap length: #{k : 0<=k<m, 0<=k+lag<n}
            counts = np.array([
                max(0, min(m, n - lag) - max(0, -lag))
                for lag in lags], dtype=float)
            counts = np.maximum(counts, 1)
            c = c / counts
        elif scale == "coeff":
            denom = np.sqrt(np.sum(np.abs(x) ** 2)
                            * np.sum(np.abs(y) ** 2))
            if denom == 0:
                err("xcov: 'coeff' برای سیگنال ثابت تعریف "
                    "نشده است (واریانس صفر)")
            c = c / denom
        if not np.iscomplexobj(c) or np.all(c.imag == 0):
            c = np.real(c)
        shape = (1, -1) if row else (-1, 1)
        return multi_out(it, [c.reshape(shape),
                              lags.astype(float).reshape(shape)])

    def analytic(name, v):
        xa = vec(name, v, "x")
        row = xa.shape[0] == 1 and xa.shape[1] > 1
        x = xa.ravel()
        if np.iscomplexobj(x) and np.any(x.imag != 0):
            err(f"{name}: x باید حقیقی باشد")
        x = np.real(x).astype(float)
        n = len(x)
        spec = np.fft.fft(x)
        mult = np.zeros(n)
        mult[0] = 1.0
        if n % 2 == 0:
            mult[n // 2] = 1.0
            mult[1:n // 2] = 2.0
        else:
            mult[1:(n + 1) // 2] = 2.0
        z = np.fft.ifft(spec * mult)
        return z, row

    def hilbert(it, a):
        if len(a) != 1:
            err("hilbert یک ورودی می‌خواهد: z = hilbert(x)")
        z, row = analytic("hilbert", a[0])
        return z.reshape(1, -1) if row else z.reshape(-1, 1)

    def envelope(it, a):
        if len(a) != 1:
            err("envelope یک ورودی می‌خواهد: e = envelope(x)")
        z, row = analytic("envelope", a[0])
        e = np.abs(z)
        return e.reshape(1, -1) if row else e.reshape(-1, 1)

    cat = "سیگنال و FFT"
    return {
        "xcov": (xcov,
                 "[c, lags] = xcov(x, y, maxlag, 'coeff')\n"
                 "کوواریانس متقابل: چون xcorr است ولی میانگین "
                 "هر سیگنال نخست کم می‌شود، پس c(0) برای x=y "
                 "مجموع مربع انحراف‌هاست. مقیاس 'none' "
                 "(پیش‌فرض) و 'biased' و 'unbiased' و 'coeff' "
                 "(نرمال‌شده به یک در تأخیر صفر برای x=y).\n"
                 "مثال: [c, lags] = xcov([1 2 3 4], 'coeff')",
                 (-1, 2), cat),
        "hilbert": (hilbert,
                    "z = hilbert(x)\n"
                    "سیگنال تحلیلی: بخش حقیقی خود x و بخش "
                    "موهومی تبدیل هیلبرت آن، با FFT (فرکانس‌های "
                    "منفی صفر و مثبت دوبرابر). اندازه‌اش پوش و "
                    "زاویه‌اش فاز لحظه‌ای است.\n"
                    "مثال: t = 0:63; z = hilbert(cos(2*pi*t/16))",
                    (-1, 1), cat),
        "envelope": (envelope,
                     "e = envelope(x)\n"
                     "پوش دامنهٔ سیگنال: اندازهٔ سیگنال تحلیلی "
                     "hilbert(x)؛ برای موج حامل مدوله‌شده دامنهٔ "
                     "لحظه‌ای را می‌دهد.\n"
                     "مثال: t = 0:63; e = envelope("
                     "2*cos(2*pi*t/16))",
                     (-1, 1), cat),
    }
