"""Phase 711: spectral noise reduction (noisereduce).

STFT-domain Wiener-style gain: the noise power spectrum is estimated
per frequency bin as a low percentile of the frame powers (or from
the first NoiseFrames frames when the recording starts with noise
only), a decision-directed a-priori SNR drives the gain, and a gain
floor prevents musical noise.  Overlap-add with a Hann window at 75%
overlap reconstructs a signal of exactly the input length.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def noisereduce(it, a):
        if len(a) < 2 or len(a) % 2 != 0:
            raise EvalError("noisereduce دو ورودی و گزینه‌های جفت "
                            "نام-مقدار می‌خواهد: [y, info] = "
                            "noisereduce(x, fs, 'Alpha', 0.9)")
        try:
            x = np.asarray(H["as_array"](a[0]), dtype=float).ravel()
        except Exception:
            raise EvalError("noisereduce: x باید بردار عددی باشد") \
                from None
        fs = float(H["scalar"](a[1]))
        if not np.isfinite(fs) or fs <= 0:
            raise EvalError("noisereduce: fs نرخ نمونه‌برداری مثبت "
                            "است")
        if x.size < 64 or not np.all(np.isfinite(x)):
            raise EvalError("noisereduce: x بردار متناهی دست‌کم "
                            "64 نمونه‌ای است")
        if x.size > 4800000:
            raise EvalError("noisereduce: سیگنال از سقف 4.8 میلیون "
                            "نمونه بزرگ‌تر است")
        opts = H["name_value"]("noisereduce", list(a[2:]),
                               ["Alpha", "GainFloor", "NoiseFrames",
                                "FrameSize"])

        def opt(name, default):
            return float(H["scalar"](opts[name])) if name in opts \
                else default

        alpha = opt("Alpha", 0.9)
        if not np.isfinite(alpha) or not 0 <= alpha < 1:
            raise EvalError("noisereduce: Alpha ضریب هموارسازی "
                            "میان 0 و 1 است")
        floor = opt("GainFloor", 0.05)
        if not 0.0 <= floor <= 1.0:
            raise EvalError("noisereduce: GainFloor میان 0 و 1 است")
        noise_frames = int(opt("NoiseFrames", 0))
        if noise_frames < 0:
            raise EvalError("noisereduce: NoiseFrames نامنفی است")
        frame = int(opt("FrameSize", 512))
        if frame < 64 or frame > 8192 or frame & (frame - 1):
            raise EvalError("noisereduce: FrameSize توان دوی میان 64 "
                            "و 8192 است")
        hop = frame // 4
        win = np.hanning(frame + 1)[:-1]     # periodic Hann
        pad = frame
        xp = np.pad(x, (pad, pad))
        starts = list(range(0, xp.size - frame + 1, hop))
        spec = np.array([np.fft.rfft(xp[s:s + frame] * win)
                         for s in starts])          # frames x bins
        power = np.abs(spec) ** 2
        if noise_frames > 0:
            nf = min(noise_frames, len(starts))
            noise_pow = power[:nf].mean(axis=0)
        else:
            noise_pow = np.percentile(power, 10, axis=0)
        noise_pow = np.maximum(noise_pow, 1e-300)
        # Decision-directed a-priori SNR (Ephraim-Malah style).
        gain = np.ones_like(power)
        prev = np.zeros(power.shape[1])
        for i in range(power.shape[0]):
            post = power[i] / noise_pow
            prior = alpha * prev + (1.0 - alpha) \
                * np.maximum(post - 1.0, 0.0)
            g = prior / (1.0 + prior)
            g = np.maximum(g, floor)
            gain[i] = g
            prev = g ** 2 * post
        clean = spec * gain
        out = np.zeros(xp.size)
        norm = np.zeros(xp.size)
        for i, s in enumerate(starts):
            seg = np.fft.irfft(clean[i], frame) * win
            out[s:s + frame] += seg
            norm[s:s + frame] += win ** 2
        out = np.where(norm > 1e-12, out / np.maximum(norm, 1e-12),
                       0.0)
        y = out[pad:pad + x.size]
        in_pow = float(np.mean(x ** 2))
        out_pow = float(np.mean(y ** 2))
        fields = ["inputRms", "outputRms", "meanGain", "noiseRms",
                  "frameCount"]
        row = {
            "inputRms": num(math.sqrt(in_pow)),
            "outputRms": num(math.sqrt(out_pow)),
            "meanGain": num(gain.mean()),
            "noiseRms": num(math.sqrt(float(noise_pow.mean()))),
            "frameCount": num(len(starts)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [y.reshape(-1, 1), info])

    return {"noisereduce": (
        noisereduce,
        "[y, info] = noisereduce(x, fs, 'Alpha', a, 'GainFloor', g, "
        "'NoiseFrames', n, 'FrameSize', f)\n"
        "حذف نویز طیفی با بهرهٔ وینر و SNR پیشین تصمیم‌محور: طیف توان "
        "نویز هر بین از صدک دهم قاب‌ها (یا میانگین n قاب نخست اگر "
        "ضبط با نویز تنها آغاز می‌شود) برآورد می‌شود، بهره کف g دارد "
        "تا نویز موسیقایی نسازد و بازسازی هم‌پوشان دقیقاً به طول x "
        "است. info RMS ورودی و خروجی، میانگین بهره و شمار قاب‌ها را "
        "دارد.\n"
        "مثال: fs = 8000; t = (0:7999)/fs; "
        "x = sin(2*pi*500*t) + 0.3*sin(2*pi*3000*t); "
        "[y, info] = noisereduce(x, fs)",
        (-1, 2), "بینایی و صوت")}
