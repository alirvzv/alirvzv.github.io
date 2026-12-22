"""Phase 715: active sonar matched filtering (sonar).

Pulse compression by correlating the received echo signal with the
transmitted reference pulse (FFT correlation, exact), envelope
detection through the analytic signal, and peak picking above a
relative threshold with a minimum separation.  Echo delay maps to
range by R = c*t/2 with the speed of sound in water by default.
The compressed envelope and the nominal range resolution c/(2B),
with B the reference bandwidth estimated from its spectrum, are
reported.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def sonar(it, a):
        if len(a) < 3 or len(a) % 2 == 0:
            raise EvalError("sonar سه ورودی و گزینه‌های جفت نام-مقدار "
                            "می‌خواهد: [ranges, amps, info] = "
                            "sonar(x, fs, pulse, 'SoundSpeed', 1500)")
        try:
            x = np.asarray(H["as_array"](a[0]), dtype=float).ravel()
            pulse = np.asarray(H["as_array"](a[2]), dtype=float).ravel()
        except Exception:
            raise EvalError("sonar: x و pulse باید بردار عددی باشند") \
                from None
        fs = float(H["scalar"](a[1]))
        if not np.isfinite(fs) or fs <= 0:
            raise EvalError("sonar: fs نرخ نمونه‌برداری مثبت است")
        if x.size < 16 or pulse.size < 4 or pulse.size > x.size \
                or not np.all(np.isfinite(x)) \
                or not np.all(np.isfinite(pulse)):
            raise EvalError("sonar: x بردار متناهی دست‌کم 16 نمونه‌ای "
                            "و pulse پالس مرجع کوتاه‌تر از x است")
        if x.size > 4000000:
            raise EvalError("sonar: سیگنال از سقف 4 میلیون نمونه "
                            "بزرگ‌تر است")
        if not np.any(pulse):
            raise EvalError("sonar: pulse سراسر صفر است")
        opts = H["name_value"]("sonar", list(a[3:]),
                               ["SoundSpeed", "Threshold",
                                "MinSeparation"])
        c = float(H["scalar"](opts["SoundSpeed"])) \
            if "SoundSpeed" in opts else 1500.0
        if not np.isfinite(c) or c <= 0:
            raise EvalError("sonar: SoundSpeed مثبت است")
        thresh = float(H["scalar"](opts["Threshold"])) \
            if "Threshold" in opts else 0.3
        if not 0 < thresh < 1:
            raise EvalError("sonar: Threshold سهمی از قلهٔ بیشینه، "
                            "میان 0 و 1 است")
        min_sep = float(H["scalar"](opts["MinSeparation"])) \
            if "MinSeparation" in opts else 0.0
        if not np.isfinite(min_sep) or min_sep < 0:
            raise EvalError("sonar: MinSeparation (متر) نامنفی است")

        # Matched filter: correlation via FFT.  corr[k] is the inner
        # product of pulse with x[k:k+len(pulse)], so an echo starting
        # at sample k peaks at index k.
        nfft = 1 << int(math.ceil(math.log2(x.size + pulse.size)))
        corr = np.fft.irfft(np.fft.rfft(x, nfft)
                            * np.conj(np.fft.rfft(pulse, nfft)),
                            nfft)[:x.size]
        # Analytic-signal envelope of the compressed output.
        spec = np.fft.fft(corr)
        h = np.zeros(x.size)
        h[0] = 1.0
        if x.size % 2 == 0:
            h[x.size // 2] = 1.0
            h[1:x.size // 2] = 2.0
        else:
            h[1:(x.size + 1) // 2] = 2.0
        env = np.abs(np.fft.ifft(spec * h))
        peak = env.max()
        if peak <= 0:
            ranges = np.zeros((0, 1))
            amps = np.zeros((0, 1))
            chosen = []
        else:
            # Local maxima above threshold, strongest first, then
            # enforce the minimum range separation.
            cand = [i for i in range(x.size)
                    if env[i] >= thresh * peak
                    and (i == 0 or env[i] >= env[i - 1])
                    and (i == x.size - 1 or env[i] >= env[i + 1])]
            cand.sort(key=lambda i: -env[i])
            sep_samp = min_sep * 2.0 * fs / c
            chosen = []
            for i in cand:
                if all(abs(i - j) > max(sep_samp, pulse.size // 2)
                       for j in chosen):
                    chosen.append(i)
            chosen.sort()
            ranges = np.array([[c * i / (2.0 * fs)] for i in chosen])
            amps = np.array([[env[i] / peak] for i in chosen])
        # Reference bandwidth: RMS bandwidth of the pulse spectrum.
        pspec = np.abs(np.fft.rfft(pulse)) ** 2
        pfreq = np.fft.rfftfreq(pulse.size, 1.0 / fs)
        if pspec.sum() > 0:
            fc = float((pfreq * pspec).sum() / pspec.sum())
            bw = float(np.sqrt(((pfreq - fc) ** 2 * pspec).sum()
                               / pspec.sum()))
        else:
            fc = bw = 0.0
        resolution = c / (2.0 * bw) if bw > 0 else float("inf")
        fields = ["envelope", "echoCount", "centerFrequencyHz",
                  "bandwidthHz", "rangeResolution", "delaysSec"]
        row = {
            "envelope": (env / peak if peak > 0 else env).reshape(-1, 1),
            "echoCount": num(len(chosen)),
            "centerFrequencyHz": num(fc),
            "bandwidthHz": num(bw),
            "rangeResolution": num(resolution),
            "delaysSec": np.array([[i / fs] for i in chosen])
            if chosen else np.zeros((0, 1)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [ranges, amps, info])

    return {"sonar": (
        sonar,
        "[ranges, amps, info] = sonar(x, fs, pulse, 'SoundSpeed', c, "
        "'Threshold', t, 'MinSeparation', d)\n"
        "سونار فعال با فیلتر منطبق: پژواک x با پالس ارسالی pulse "
        "همبسته می‌شود (فشرده‌سازی پالس)، پوش سیگنال تحلیلی قله‌های "
        "بالای سهم t از بیشینه را با جدایی کمینهٔ d متر می‌گیرد و "
        "تأخیر هر پژواک با R = c*t/2 به برد تبدیل می‌شود (c پیش‌فرض "
        "1500 متر بر ثانیه در آب). amps دامنهٔ نسبی هر پژواک و info "
        "پوش فشرده، بسامد مرکزی و پهنای باند پالس و تفکیک‌پذیری برد "
        "c/(2B) را دارد.\n"
        "مثال: fs = 48000; t = (0:479)/fs; "
        "pulse = sin(2*pi*5000*t) .* hann(480)'; "
        "x = [zeros(1,4800), pulse, zeros(1,4800)]; "
        "[ranges, amps] = sonar(x, fs, pulse)",
        (-1, 3), "بینایی و صوت")}
