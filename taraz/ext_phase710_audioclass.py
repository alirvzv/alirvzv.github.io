"""Phase 710: audio classification (audioclass).

Feature-based classification into silence / tone / noise / voiced:
RMS level, zero-crossing rate, spectral centroid, bandwidth,
flatness and rolloff, dominant frequency, and harmonicity from the
normalised autocorrelation peak.  Scores are soft (each in [0,1],
summing to 1) so borderline signals show their ambiguity instead of a
forced label, and every feature behind the decision is reported.
"""
import math

_CLASSES = ["silence", "tone", "noise", "voiced"]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def audioclass(it, a):
        if len(a) != 2:
            raise EvalError("audioclass دو ورودی می‌خواهد: "
                            "[label, scores, info] = audioclass(x, fs)")
        try:
            x = np.asarray(H["as_array"](a[0]), dtype=float).ravel()
        except Exception:
            raise EvalError("audioclass: x باید بردار عددی باشد") \
                from None
        fs = float(H["scalar"](a[1]))
        if not np.isfinite(fs) or fs <= 0:
            raise EvalError("audioclass: fs نرخ نمونه‌برداری مثبت است")
        if x.size < 16 or not np.all(np.isfinite(x)):
            raise EvalError("audioclass: x بردار متناهی دست‌کم "
                            "16 نمونه‌ای است")
        if x.size > 4800000:
            raise EvalError("audioclass: سیگنال از سقف 4.8 میلیون "
                            "نمونه بزرگ‌تر است")

        rms = float(np.sqrt(np.mean(x ** 2)))
        peak = float(np.max(np.abs(x)))
        xc = x - x.mean()
        zcr = float(np.mean(np.abs(np.diff(np.sign(xc))) > 0)) \
            if x.size > 1 else 0.0
        win = np.hanning(x.size)
        spec = np.abs(np.fft.rfft(xc * win))
        freqs = np.fft.rfftfreq(x.size, 1.0 / fs)
        power = spec ** 2
        total = power.sum()
        if total > 0:
            centroid = float((freqs * power).sum() / total)
            bandwidth = float(np.sqrt(((freqs - centroid) ** 2
                                       * power).sum() / total))
            cum = np.cumsum(power) / total
            rolloff = float(freqs[np.searchsorted(cum, 0.85)])
            flatness = float(np.exp(np.mean(np.log(power + 1e-300)))
                             / np.mean(power))
            dom = float(freqs[int(np.argmax(power))])
            # Share of power within +-2 bins of the dominant peak.
            k = int(np.argmax(power))
            lo, hi = max(0, k - 2), min(power.size, k + 3)
            peak_share = float(power[lo:hi].sum() / total)
        else:
            centroid = bandwidth = rolloff = dom = 0.0
            flatness = peak_share = 0.0
        # Harmonicity: strongest normalised autocorrelation lag in
        # the 50-1000 Hz pitch range.
        nfft = 1 << int(math.ceil(math.log2(2 * x.size)))
        sp = np.fft.rfft(xc, nfft)
        ac = np.fft.irfft(sp * np.conj(sp), nfft)[:x.size]
        harmonicity = 0.0
        if ac[0] > 0:
            ac = ac / ac[0]
            lo = max(1, int(fs / 1000.0))
            hi = min(x.size - 1, int(fs / 50.0))
            if hi > lo:
                harmonicity = float(np.max(ac[lo:hi + 1]))

        # Soft scores from the features.
        s_silence = 1.0 / (1.0 + (rms / 1e-4) ** 2)
        s_tone = peak_share ** 2 * (1.0 - flatness)
        s_noise = flatness * (1.0 - max(harmonicity, 0.0))
        s_voiced = max(harmonicity, 0.0) * (1.0 - peak_share) \
            * (1.0 - flatness)
        raw = np.array([s_silence, s_tone, s_noise, s_voiced])
        if rms <= 1e-12:
            raw = np.array([1.0, 0.0, 0.0, 0.0])
        scores = raw / raw.sum() if raw.sum() > 0 \
            else np.array([0.0, 0.0, 1.0, 0.0])
        label = _CLASSES[int(np.argmax(scores))]
        fields = ["rms", "peak", "zeroCrossingRate", "centroidHz",
                  "bandwidthHz", "rolloffHz", "flatness",
                  "dominantHz", "peakShare", "harmonicity", "classes"]
        row = {
            "rms": num(rms),
            "peak": num(peak),
            "zeroCrossingRate": num(zcr),
            "centroidHz": num(centroid),
            "bandwidthHz": num(bandwidth),
            "rolloffHz": num(rolloff),
            "flatness": num(flatness),
            "dominantHz": num(dom),
            "peakShare": num(peak_share),
            "harmonicity": num(harmonicity),
            "classes": "silence tone noise voiced",
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [label, scores.reshape(1, -1), info])

    return {"audioclass": (
        audioclass,
        "[label, scores, info] = audioclass(x, fs)\n"
        "طبقه‌بندی صدا بر پایهٔ ویژگی: سکوت (silence)، تن خالص "
        "(tone)، نویز (noise) یا صدای واک‌دار (voiced). scores امتیاز "
        "نرم هر چهار کلاس با همان ترتیب و مجموع یک است و info ویژگی‌های "
        "پشت تصمیم را دارد: RMS، نرخ عبور از صفر، مرکز و پهنای طیف، "
        "بسامد چیره، تخت‌بودن طیف و هارمونیک‌بودن از قلهٔ خودهمبستگی "
        "نرمال‌شده در بازهٔ گام 50 تا 1000 هرتز.\n"
        "مثال: fs = 8000; t = (0:7999)/fs; "
        "[label, scores] = audioclass(sin(2*pi*1000*t), fs)",
        (-1, 3), "بینایی و صوت")}
