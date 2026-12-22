"""Phase 304: cpsd and mscohere (Welch cross-spectrum).

spectrogram/pwelch already exist; the two-signal spectral
tools were missing. Both use Welch averaging (scipy.signal
csd/coherence) with MATLAB-style window/noverlap/nfft/fs
arguments. Coherence |Pxy|^2/(Pxx Pyy) lies in [0, 1] and is
1 exactly where y is a linear filtering of x.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    multi_out = H["multi_out"]

    def err(msg):
        raise EvalError(msg)

    def signal_vec(name, v, what):
        if text_of(v) is not None:
            err(f"{name}: {what} عددی است، نه رشته")
        a = as_array(v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.size == 0 or min(a.shape) != 1:
            err(f"{name}: {what} بردار سیگنال ناتهی است")
        a = a.ravel()
        if not np.all(np.isfinite(a)):
            err(f"{name}: {what} باید متناهی باشد")
        return a

    def parse(name, a):
        if not 2 <= len(a) <= 6:
            err(f"{name} دو تا شش ورودی می‌خواهد: "
                f"[pxy, f] = {name}(x, y, window, noverlap, "
                "nfft, fs)")
        x = signal_vec(name, a[0], "x")
        y = signal_vec(name, a[1], "y")
        if len(x) != len(y):
            err(f"{name}: x و y هم‌طول‌اند "
                f"({len(x)} در برابر {len(y)})")
        if len(x) < 4:
            err(f"{name}: دست‌کم 4 نمونه لازم است")
        window, noverlap, nfft, fs = None, None, None, 1.0
        rest = list(a[2:])
        if rest:
            wv = signal_vec(name, rest[0], "window")
            if wv.size == 1:
                L = float(np.real(wv[0]))
                if L != int(L) or L < 2 or L > len(x):
                    err(f"{name}: طول پنجره عدد صحیح میان 2 و "
                        "طول سیگنال است")
                window = int(L)
            else:
                if len(wv) > len(x):
                    err(f"{name}: پنجره از سیگنال بلندتر است")
                if np.iscomplexobj(wv) and np.any(wv.imag != 0):
                    err(f"{name}: پنجره حقیقی است")
                window = np.real(wv).astype(float)
            rest = rest[1:]
        nums = []
        for v in rest:
            av = signal_vec(name, v, "ورودی عددی")
            if av.size != 1 or (np.iscomplexobj(av)
                                and av[0].imag != 0):
                err(f"{name}: noverlap و nfft و fs اسکالرند")
            nums.append(float(np.real(av[0])))
        if len(nums) >= 1:
            noverlap = nums[0]
            if noverlap != int(noverlap) or noverlap < 0:
                err(f"{name}: noverlap عدد صحیح نامنفی است")
            noverlap = int(noverlap)
        if len(nums) >= 2:
            nfft = nums[1]
            if nfft != int(nfft) or nfft < 2:
                err(f"{name}: nfft عدد صحیح دست‌کم 2 است")
            nfft = int(nfft)
        if len(nums) >= 3:
            fs = nums[2]
            if not fs > 0:
                err(f"{name}: fs نرخ نمونه‌برداری مثبت است")
        seg = window if isinstance(window, int) else (
            len(window) if window is not None
            else min(256, len(x)))
        if noverlap is not None and noverlap >= seg:
            err(f"{name}: noverlap باید از طول پنجره "
                f"({seg}) کمتر باشد")
        if nfft is not None and nfft < seg:
            err(f"{name}: nfft از طول پنجره کمتر نیست")
        return x, y, window, noverlap, nfft, fs

    def make(name, kind):
        def fn(it, a):
            x, y, window, noverlap, nfft, fs = parse(name, a)
            from scipy import signal
            if isinstance(window, int):
                kw = dict(fs=fs, window="hann", nperseg=window,
                          noverlap=noverlap, nfft=nfft)
            elif window is not None:
                kw = dict(fs=fs, window=window,
                          nperseg=len(window),
                          noverlap=noverlap, nfft=nfft)
            else:
                kw = dict(fs=fs, window="hann",
                          nperseg=min(256, len(x)),
                          noverlap=noverlap, nfft=nfft)
            try:
                if kind == "cpsd":
                    f, pxy = signal.csd(x, y, **kw)
                    out = np.asarray(pxy).reshape(-1, 1)
                else:
                    f, coh = signal.coherence(x, y, **kw)
                    out = np.clip(np.real(coh), 0.0, 1.0) \
                        .reshape(-1, 1)
            except ValueError as exc:
                err(f"{name}: ورودی‌ها شدنی نیستند ({exc})")
            return multi_out(it, [out,
                                  np.asarray(f, float)
                                  .reshape(-1, 1)])
        return fn

    cat = "سیگنال و FFT"
    tail = ("window طول یا بردار پنجرهٔ هان (پیش‌فرض 256 یا "
            "طول سیگنال)، noverlap هم‌پوشانی نمونه‌ای، nfft "
            "طول FFT و fs نرخ نمونه‌برداری است؛ خروجی‌ها ستونی.")
    return {
        "cpsd": (make("cpsd", "cpsd"),
                 "[pxy, f] = cpsd(x, y, window, noverlap, "
                 "nfft, fs)\n"
                 "چگالی طیفی متقابل ولش دو سیگنال هم‌طول: "
                 "pxy مختلط است و فازش تأخیر y نسبت به x را "
                 "در هر فرکانس می‌دهد. " + tail + "\n"
                 "مثال: t = 0:255; x = sin(2*pi*10*t/256); "
                 "[pxy, f] = cpsd(x, x, 64, 32, 256, 256)",
                 (-1, 2), cat),
        "mscohere": (make("mscohere", "coh"),
                     "[cxy, f] = mscohere(x, y, window, "
                     "noverlap, nfft, fs)\n"
                     "همدوسی مربعی میان دو سیگنال: "
                     "|Pxy|^2/(Pxx*Pyy) میان 0 و 1؛ یک یعنی y "
                     "در آن فرکانس پالایش خطی x است و نزدیک "
                     "صفر یعنی رابطهٔ خطی نیست. " + tail + "\n"
                     "مثال: t = 0:255; x = sin(2*pi*10*t/256); "
                     "[cxy, f] = mscohere(x, 2*x, 64, 32, 256, "
                     "256)",
                     (-1, 2), cat),
    }
