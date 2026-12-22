"""Phase 739: wavelet2 (continuous wavelet transform, Morlet).

Analytic Morlet wavelet with centre angular frequency w0 = 6,
evaluated in the frequency domain: for scale s (in samples) the
multiplier is exp(-(s*w - w0)^2/2) on positive frequencies, zero
elsewhere, so W is the analytic CWT and |W| its scalogram.  The
normalisation makes a unit-amplitude cosine at the matched
frequency give |W| = 1.  freqs = w0*fs/(2*pi*s).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    text_of = H["text_of"]

    def num(v):
        return np.array([[float(v)]])

    def wavelet2(it, a):
        if len(a) not in (2, 3):
            raise EvalError("wavelet2 دو یا سه ورودی می‌خواهد: "
                            "[W, freqs, info] = wavelet2(x, scales, fs)")
        if text_of(a[0]) is not None or text_of(a[1]) is not None:
            raise EvalError("wavelet2: x و scales عددی‌اند، نه رشته")
        x = H["as_array"](a[0])
        sc = H["as_array"](a[1])
        if not isinstance(x, np.ndarray) or x.ndim != 2 or min(x.shape) != 1 \
                or x.size < 8:
            raise EvalError("wavelet2: x بردار سیگنال با دست‌کم 8 نمونه است")
        if not isinstance(sc, np.ndarray) or sc.ndim != 2 or min(sc.shape) != 1 \
                or sc.size == 0:
            raise EvalError("wavelet2: scales بردار مقیاس‌هاست")
        if np.iscomplexobj(x) and np.any(x.imag != 0):
            raise EvalError("wavelet2: x باید حقیقی باشد")
        x = np.real(x).astype(float).ravel()
        scales = np.real(sc).astype(float).ravel()
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(scales))):
            raise EvalError("wavelet2: ورودی‌ها باید متناهی باشند")
        if np.any(scales <= 0):
            raise EvalError("wavelet2: scales باید مثبت باشند")
        if len(x) > 200000 or len(scales) > 2000:
            raise EvalError("wavelet2: اندازه بیش از حد پشتیبانی است")
        fs = 1.0
        if len(a) == 3:
            fs = float(H["scalar"](a[2]))
            if fs <= 0:
                raise EvalError("wavelet2: fs باید مثبت باشد")
        n = len(x)
        w0 = 6.0
        omega = 2 * np.pi * np.fft.fftfreq(n)
        X = np.fft.fft(x - np.mean(x))
        W = np.empty((len(scales), n), dtype=complex)
        for i, s in enumerate(scales):
            psi = np.where(omega > 0, np.exp(-((s * omega - w0) ** 2) / 2), 0.0)
            W[i] = 2.0 * np.fft.ifft(X * psi)
        freqs = w0 * fs / (2 * np.pi * scales)
        peak = np.unravel_index(np.argmax(np.abs(W)), W.shape)
        fields = ["scales", "peakScale", "peakFreq", "peakIndex", "w0"]
        row = {
            "scales": scales.reshape(1, -1),
            "peakScale": num(scales[peak[0]]),
            "peakFreq": num(freqs[peak[0]]),
            "peakIndex": num(peak[1] + 1),
            "w0": num(w0),
        }
        return multi_out(it, [W, freqs.reshape(-1, 1),
                              StructArray(fields, [[row]])])

    return {"wavelet2": (
        wavelet2,
        "[W, freqs, info] = wavelet2(x, scales, fs)\n"
        "موجک پیوستهٔ مورلهٔ تحلیلی با بسامد مرکزی 6: W ماتریس مختلط "
        "مقیاس×زمان و قدرمطلقش اسکالوگرام است؛ محاسبه در حوزهٔ بسامد و "
        "نرم‌سازی چنان است که کسینوس دامنه‌واحد در بسامد منطبق قدرمطلق "
        "یک بدهد. freqs بسامد متناظر هر مقیاس برحسب هرتز است و info "
        "مقیاس و بسامد و جای قله را دارد.\n"
        "مثال: t = (0:255)/256; x = cos(2*pi*16*t); "
        "[W, freqs, info] = wavelet2(x, 2.^(1:0.25:6), 256)",
        (-1, 3), "پردازش سیگنال و تصویر")}
