"""Phase 361: MFCC and STFT (audioread/audiowrite already exist, 204).

stft: framed Hann-windowed rFFT magnitude/phase. mfcc: pre-emphasis,
framing, mel filterbank (HTK mel scale), log energies, DCT-II.
Frames are columns; frame length 25 ms, hop 10 ms by default.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]

    def signal(a, name):
        try:
            x = np.asarray(H["as_array"](a), dtype=float)
        except Exception:
            raise EvalError(f"{name}: سیگنال باید بردار عددی باشد") from None
        if x.ndim != 2 or min(x.shape) != 1 or x.size == 0:
            raise EvalError(f"{name}: سیگنال باید بردار ناتهی باشد")
        x = x.ravel()
        if not np.all(np.isfinite(x)):
            raise EvalError(f"{name}: سیگنال نباید NaN یا Inf داشته باشد")
        return x

    def pos_scalar(a, name, what, integer=False):
        try:
            v = float(H["scalar"](a))
        except EvalError:
            raise EvalError(f"{name}: {what} باید عدد اسکالر باشد") from None
        if not math.isfinite(v) or v <= 0 or (integer and v != int(v)):
            raise EvalError(f"{name}: {what} باید مثبت"
                            + (" و صحیح" if integer else "") + " باشد")
        return int(v) if integer else v

    def frames(x, win, hop):
        if len(x) < win:
            x = np.pad(x, (0, win - len(x)))
        n = 1 + (len(x) - win) // hop
        idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
        return x[idx].T  # win x nframes

    def stft(it, a):
        if len(a) not in (2, 3, 4):
            raise EvalError("stft دو تا چهار ورودی می‌خواهد: "
                            "[S, f, t] = stft(x, fs, winLen, hop)")
        x = signal(a[0], "stft")
        fs = pos_scalar(a[1], "stft", "نرخ نمونه‌برداری fs")
        win = pos_scalar(a[2], "stft", "طول پنجره", True) \
            if len(a) >= 3 else 256
        hop = pos_scalar(a[3], "stft", "گام hop", True) \
            if len(a) == 4 else max(1, win // 2)
        if win < 4:
            raise EvalError("stft: طول پنجره دست‌کم 4 است")
        fr = frames(x, win, hop)
        w = np.hanning(win)[:, None]
        S = np.fft.rfft(fr * w, axis=0)
        f = (np.arange(S.shape[0]) * fs / win).reshape(-1, 1)
        t = ((np.arange(S.shape[1]) * hop + win / 2) / fs).reshape(1, -1)
        return multi_out(it, [S, f, t])

    def mfcc(it, a):
        if len(a) not in (2, 3, 4):
            raise EvalError("mfcc دو تا چهار ورودی می‌خواهد: "
                            "C = mfcc(x, fs, numCoeffs, numFilters)")
        x = signal(a[0], "mfcc")
        fs = pos_scalar(a[1], "mfcc", "نرخ نمونه‌برداری fs")
        ncoef = pos_scalar(a[2], "mfcc", "شمار ضرایب", True) \
            if len(a) >= 3 else 13
        nfilt = pos_scalar(a[3], "mfcc", "شمار فیلترهای مل", True) \
            if len(a) == 4 else 26
        if ncoef > nfilt:
            raise EvalError("mfcc: شمار ضرایب از شمار فیلترها بیشتر نیست")
        # pre-emphasis, 25 ms frames, 10 ms hop
        y = np.append(x[0], x[1:] - 0.97 * x[:-1])
        win = max(16, int(round(0.025 * fs)))
        hop = max(1, int(round(0.010 * fs)))
        nfft = 1 << int(math.ceil(math.log2(win)))
        fr = frames(y, win, hop) * np.hamming(win)[:, None]
        power = (np.abs(np.fft.rfft(fr, n=nfft, axis=0)) ** 2) / nfft
        # mel filterbank between 0 and fs/2 (HTK scale)
        mel = lambda f: 2595 * math.log10(1 + f / 700.0)
        inv = lambda m: 700 * (10 ** (m / 2595.0) - 1)
        pts = [inv(m) for m in np.linspace(mel(0), mel(fs / 2), nfilt + 2)]
        bins = [int(math.floor((nfft + 1) * p / fs)) for p in pts]
        fb = np.zeros((nfilt, nfft // 2 + 1))
        for j in range(nfilt):
            lo, ce, hi = bins[j], bins[j + 1], bins[j + 2]
            for k in range(lo, ce):
                if ce > lo:
                    fb[j, k] = (k - lo) / (ce - lo)
            for k in range(ce, hi):
                if hi > ce:
                    fb[j, k] = (hi - k) / (hi - ce)
        energies = fb @ power
        log_e = np.log(np.maximum(energies, 1e-12))
        # DCT-II (unnormalised, as in classic MFCC recipes)
        n = np.arange(nfilt)
        dct = np.cos(np.pi * np.outer(np.arange(ncoef), n + 0.5) / nfilt)
        C = dct @ log_e
        return C

    cat = "پردازش سیگنال"
    return {
        "stft": (stft,
                 "[S, f, t] = stft(x, fs, winLen, hop)\n"
                 "تبدیل فوریهٔ کوتاه‌مدت با پنجرهٔ هان: ستون‌های S طیف "
                 "مختلط هر قاب، f فرکانس هر سطر (هرتز) و t زمان مرکز هر "
                 "قاب (ثانیه). پیش‌فرض winLen=256 و hop نصف پنجره است.\n"
                 "مثال: [S, f, t] = stft(sin(2*pi*440*(0:7999)/8000), 8000)",
                 (-1, 3), cat),
        "mfcc": (mfcc,
                 "C = mfcc(x, fs, numCoeffs, numFilters)\n"
                 "ضرایب کپسترال فرکانس مل: پیش‌تأکید 0.97، قاب 25 میلی‌ثانیه "
                 "با گام 10 میلی‌ثانیه، بانک فیلتر مل و DCT-II. هر ستون C "
                 "یک قاب و سطر نخست ضریب صفر (انرژی) است. پیش‌فرض 13 ضریب "
                 "و 26 فیلتر.\n"
                 "مثال: C = mfcc(sin(2*pi*440*(0:7999)/8000), 8000)",
                 (-1, 1), cat),
    }
