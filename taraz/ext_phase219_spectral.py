"""Phase 219: spectrogram2 and pwelch2 (Welch spectral estimates).

Named with a 2 suffix because the core already provides
spectrogram/pwelch.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    multi_out = H["multi_out"]

    def err(msg):
        raise EvalError(msg)

    def signal_vec(name, v):
        if text_of(v) is not None:
            err(f"{name}: x بردار سیگنال عددی است، نه رشته")
        a = as_array(v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.size == 0 or min(a.shape) != 1:
            err(f"{name}: x بردار سیگنال ناتهی است")
        a = a.ravel()
        if not np.all(np.isfinite(a)):
            err(f"{name}: x باید متناهی باشد (NaN و Inf نه)")
        return a

    def parse(name, a, default_window):
        """x[, window[, noverlap[, nfft[, fs]]]] positional form."""
        x = signal_vec(name, a[0])
        rest = list(a[1:])
        window = None
        noverlap = None
        nfft = None
        fs = 1.0
        if rest:
            w = rest.pop(0)
            if text_of(w) is not None:
                err(f"{name}: پنجره طول اسکالر یا بردار وزن‌هاست")
            wa = as_array(w)
            if not isinstance(wa, np.ndarray) or wa.ndim != 2:
                err(f"{name}: پنجره طول اسکالر یا بردار وزن‌هاست")
            if wa.size == 1:
                length = float(wa.ravel()[0].real)
                if length != int(length) or length < 1:
                    err(f"{name}: طول پنجره عدد صحیح مثبت است")
                window = int(length)
            else:
                if min(wa.shape) != 1:
                    err(f"{name}: بردار پنجره یک‌بعدی است")
                window = wa.ravel().astype(float)
                if not np.all(np.isfinite(window)):
                    err(f"{name}: وزن‌های پنجره متناهی‌اند")
        if window is None:
            window = min(default_window, len(x))
        win_len = window if isinstance(window, int) else len(window)
        if win_len > len(x):
            err(f"{name}: طول پنجره از طول سیگنال بیشتر است")
        if rest:
            v = rest.pop(0)
            va = as_array(v) if text_of(v) is None else None
            if va is None or not isinstance(va, np.ndarray) \
                    or va.size != 1:
                err(f"{name}: noverlap اسکالر است")
            noverlap = float(va.ravel()[0].real)
            if noverlap != int(noverlap) or noverlap < 0 \
                    or noverlap >= win_len:
                err(f"{name}: noverlap عدد صحیح میان 0 و طول "
                    "پنجره منهای 1 است")
            noverlap = int(noverlap)
        if rest:
            v = rest.pop(0)
            va = as_array(v) if text_of(v) is None else None
            if va is None or not isinstance(va, np.ndarray) \
                    or va.size != 1:
                err(f"{name}: nfft اسکالر است")
            nfft = float(va.ravel()[0].real)
            if nfft != int(nfft) or nfft < win_len:
                err(f"{name}: nfft عدد صحیح دست‌کم طول پنجره است")
            nfft = int(nfft)
        if rest:
            v = rest.pop(0)
            va = as_array(v) if text_of(v) is None else None
            if va is None or not isinstance(va, np.ndarray) \
                    or va.size != 1:
                err(f"{name}: fs اسکالر است")
            fs = float(va.ravel()[0].real)
            if not fs > 0:
                err(f"{name}: fs نرخ نمونه‌برداری مثبت است")
        if rest:
            err(f"{name}: ورودی‌ها x و window و noverlap و nfft و "
                "fs اند")
        if noverlap is None:
            noverlap = win_len // 2
        if nfft is None:
            nfft = max(256, 2 ** int(np.ceil(np.log2(win_len))))
        return x, window, noverlap, nfft, fs

    def spectrogram2(it, a):
        if not a or len(a) > 5:
            err("spectrogram2 یک تا پنج ورودی می‌خواهد: "
                "[S, F, T, P] = spectrogram2(x, window, noverlap, "
                "nfft, fs)")
        x, window, noverlap, nfft, fs = parse("spectrogram2", a, 256)
        from scipy import signal
        freqs, times, S = signal.spectrogram(
            x, fs=fs, window="hann"
            if isinstance(window, int) else window,
            nperseg=window if isinstance(window, int)
            else len(window),
            noverlap=noverlap, nfft=nfft, detrend=False,
            scaling="density", mode="complex")
        # scipy's complex mode already returns the STFT scaled so
        # that |S|^2 is the PSD estimate P.
        P = np.abs(S) ** 2
        return multi_out(it, [S, freqs.reshape(-1, 1),
                              times.reshape(1, -1), P])

    def pwelch2(it, a):
        if not a or len(a) > 5:
            err("pwelch2 یک تا پنج ورودی می‌خواهد: "
                "[Pxx, F] = pwelch2(x, window, noverlap, nfft, fs)")
        x, window, noverlap, nfft, fs = parse("pwelch2", a, 256)
        from scipy import signal
        freqs, Pxx = signal.welch(
            x, fs=fs, window="hann"
            if isinstance(window, int) else window,
            nperseg=window if isinstance(window, int)
            else len(window),
            noverlap=noverlap, nfft=nfft, detrend=False,
            scaling="density")
        return multi_out(it, [Pxx.reshape(-1, 1),
                              freqs.reshape(-1, 1)])

    cat = "سیگنال و FFT"
    return {
        "spectrogram2": (spectrogram2,
                         "[S, F, T, P] = spectrogram2(x, window, "
                         "noverlap, nfft, fs)\n"
                         "طیف‌نگارهٔ تبدیل فوریهٔ زمان‌کوتاه: S "
                         "ماتریس مختلط STFT (سطر فرکانس، ستون زمان)، "
                         "F فرکانس‌ها، T زمان مرکز هر قطعه و P = "
                         "|S|^2 چگالی توان هر قطعه است. window طول "
                         "پنجرهٔ هان یا بردار وزن‌ها، noverlap "
                         "هم‌پوشانی (پیش‌فرض نصف پنجره)، nfft طول "
                         "FFT و fs نرخ نمونه‌برداری (پیش‌فرض 1) "
                         "است؛ بی window طول 256 یا طول سیگنال، هر "
                         "کدام کوچک‌تر، گرفته می‌شود. (نام "
                         "spectrogram در هسته هست؛ این گونه "
                         "spectrogram2 است.)\n"
                         "مثال: [S, F, T, P] = spectrogram2("
                         "sin(2*pi*0.1*(0:255)'), 64, 32, 128, 1)",
                         (-1, 4), cat),
        "pwelch2": (pwelch2,
                    "[Pxx, F] = pwelch2(x, window, noverlap, nfft, "
                    "fs)\n"
                    "برآورد چگالی طیفی توان به روش ولچ: میانگین "
                    "پریودوگرام قطعه‌های هم‌پوشان با پنجرهٔ هان؛ "
                    "Pxx چگالی توان (توان بر هرتز) و F فرکانس‌های "
                    "متناظر ستونی‌اند و انتگرال Pxx روی F توان "
                    "سیگنال است. window و noverlap و nfft و fs چون "
                    "spectrogram2 اند. (نام pwelch در هسته هست؛ این "
                    "گونه pwelch2 است.)\n"
                    "مثال: [Pxx, F] = pwelch2("
                    "sin(2*pi*0.1*(0:255)'), 64, 32, 128, 1)",
                    (-1, 2), cat),
    }
