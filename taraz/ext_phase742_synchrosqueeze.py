"""Phase 742: synchrosqueeze (synchrosqueezed STFT).

Short-time Fourier transform with a Hann window, then each
coefficient is reassigned in frequency to the local instantaneous
frequency estimated from the derivative-window STFT,
omega_hat = omega - Im(V_g' / V_g) / (2 pi)  (cycles/sample),
and accumulated into the nearest frequency bin.  Energy that the
STFT smears over the window bandwidth collapses onto the ridge.
S is magnitude, freqs x frames; info carries the ridge frequency
per frame and the normalised entropy (lower = sharper).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    text_of = H["text_of"]

    def num(v):
        return np.array([[float(v)]])

    def synchrosqueeze(it, a):
        if len(a) not in (1, 2, 3):
            raise EvalError("synchrosqueeze یک تا سه ورودی می‌خواهد: "
                            "[S, freqs, info] = synchrosqueeze(x, fs, window)")
        if text_of(a[0]) is not None:
            raise EvalError("synchrosqueeze: x بردار عددی است، نه رشته")
        x = H["as_array"](a[0])
        if not isinstance(x, np.ndarray) or x.ndim != 2 or min(x.shape) != 1 \
                or x.size < 32:
            raise EvalError("synchrosqueeze: x بردار سیگنال با دست‌کم 32 نمونه است")
        if np.iscomplexobj(x) and np.any(x.imag != 0):
            raise EvalError("synchrosqueeze: x باید حقیقی باشد")
        x = np.real(x).astype(float).ravel()
        if not np.all(np.isfinite(x)):
            raise EvalError("synchrosqueeze: x باید متناهی باشد")
        if len(x) > 200000:
            raise EvalError("synchrosqueeze: طول سیگنال بیش از 200000 پشتیبانی نمی‌شود")
        fs = 1.0
        if len(a) >= 2:
            fs = float(H["scalar"](a[1]))
            if fs <= 0:
                raise EvalError("synchrosqueeze: fs باید مثبت باشد")
        n = len(x)
        win = min(256, 2 ** int(np.floor(np.log2(n))))
        if len(a) == 3:
            wv = H["scalar"](a[2])
            if wv != int(wv) or wv < 16 or wv > n:
                raise EvalError("synchrosqueeze: window عدد صحیح میان 16 و طول سیگنال است")
            win = int(wv)
        hop = max(1, win // 4)
        t = np.arange(win)
        g = 0.5 - 0.5 * np.cos(2 * np.pi * t / (win - 1))
        # dg/dt in samples; derivative of the Hann window.
        gp = (np.pi / (win - 1)) * np.sin(2 * np.pi * t / (win - 1))
        starts = list(range(0, n - win + 1, hop))
        if not starts:
            starts = [0]
        nfft = win
        nbins = nfft // 2 + 1
        freqs = np.fft.rfftfreq(nfft) * fs
        df = fs / nfft
        S = np.zeros((nbins, len(starts)))
        Vmag = np.zeros((nbins, len(starts)))
        for fi, st in enumerate(starts):
            seg = x[st:st + win]
            V = np.fft.rfft(seg * g, nfft)
            Vp = np.fft.rfft(seg * gp, nfft)
            Vmag[:, fi] = np.abs(V)
            thresh = 1e-6 * max(np.max(np.abs(V)), 1e-300)
            strong = np.abs(V) > thresh
            # Instantaneous frequency (cycles/sample): derivative
            # window gives d/dt arg V = omega - Im(Vp/V)... sign
            # fixed so a pure tone reassigns onto its own bin.
            omega_hat = freqs / fs - np.imag(
                np.where(strong, Vp / np.where(strong, V, 1.0), 0.0)) / (2 * np.pi)
            target = np.round(omega_hat * nfft).astype(int)
            ok = strong & (target >= 0) & (target < nbins)
            np.add.at(S[:, fi], target[ok], np.abs(V[ok]))
        ridge = freqs[np.argmax(S, axis=0)]
        p = S.ravel() / max(S.sum(), 1e-300)
        p = p[p > 0]
        entropy = float(-np.sum(p * np.log(p)) / np.log(len(p))) if len(p) > 1 else 0.0
        pv = Vmag.ravel() / max(Vmag.sum(), 1e-300)
        pv = pv[pv > 0]
        entropy_stft = float(-np.sum(pv * np.log(pv)) / np.log(len(pv))) \
            if len(pv) > 1 else 0.0
        fields = ["ridgeFreq", "entropy", "entropyStft", "window", "hop"]
        row = {
            "ridgeFreq": ridge.reshape(1, -1),
            "entropy": num(entropy),
            "entropyStft": num(entropy_stft),
            "window": num(win),
            "hop": num(hop),
        }
        return multi_out(it, [S, freqs.reshape(-1, 1),
                              StructArray(fields, [[row]])])

    return {"synchrosqueeze": (
        synchrosqueeze,
        "[S, freqs, info] = synchrosqueeze(x, fs, window)\n"
        "فشرده‌سازی همگام: تبدیل فوریهٔ زمان‌کوتاه با پنجرهٔ هان، سپس هر "
        "ضریب به بسامد آنی محلی‌اش (از STFT پنجرهٔ مشتق) بازنشانده و در "
        "نزدیک‌ترین سطل بسامدی انباشته می‌شود؛ انرژی پخش‌شده روی پهنای "
        "پنجره روی خط‌الرأس جمع می‌شود. S قدرمطلق بسامد×قاب است و info "
        "بسامد خط‌الرأس هر قاب و آنتروپی نرمال‌شده را دارد.\n"
        "مثال: t = (0:1023)/1024; x = cos(2*pi*(20*t + 40*t.^2)); "
        "[S, freqs, info] = synchrosqueeze(x, 1024, 128)",
        (-1, 3), "پردازش سیگنال و تصویر")}
