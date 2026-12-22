"""Phase 714: FMCW radar range-Doppler processing (radar).

The input is the complex beat-signal matrix of an FMCW radar
(fast-time samples in rows, chirps/pulses in columns).  A windowed
FFT along fast time gives range (beat frequency fb maps to
R = c*T*fb/(2B)), a second FFT along slow time gives Doppler
(fd = 2v/lambda), and targets are picked from the range-Doppler map
by cell-averaging CFAR: a cell must exceed alpha times the mean of
its surrounding training ring.  Detected targets are returned as
[range, velocity, magnitudeDb] rows, strongest first.
"""
import math

_C = 299792458.0


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def radar(it, a):
        if len(a) < 5 or len(a) % 2 == 0:
            raise EvalError("radar پنج ورودی و گزینه‌های جفت نام-مقدار "
                            "می‌خواهد: [targets, map, info] = "
                            "radar(X, fs, bandwidth, chirpTime, "
                            "carrier)")
        try:
            X = np.asarray(H["as_array"](a[0]), dtype=complex)
        except Exception:
            raise EvalError("radar: X باید ماتریس عددی مختلط باشد") \
                from None
        if X.ndim != 2 or min(X.shape) < 8 \
                or not np.all(np.isfinite(X)):
            raise EvalError("radar: X ماتریس سیگنال ضربانی با نمونهٔ "
                            "سریع در ردیف و چیرپ در ستون، دست‌کم 8×8 "
                            "و متناهی است")
        if X.size > 4000000:
            raise EvalError("radar: داده از سقف 4 میلیون مقدار "
                            "بزرگ‌تر است")
        names = ["fs", "bandwidth", "chirpTime", "carrier"]
        vals = [float(H["scalar"](a[i + 1])) for i in range(4)]
        for name, v in zip(names, vals):
            if not np.isfinite(v) or v <= 0:
                raise EvalError(f"radar: {name} مثبت است")
        fs, bw, chirp, carrier = vals
        opts = H["name_value"]("radar", list(a[5:]),
                               ["Threshold", "MaxTargets"])
        alpha = float(H["scalar"](opts["Threshold"])) \
            if "Threshold" in opts else 10.0
        if not np.isfinite(alpha) or alpha <= 1:
            raise EvalError("radar: Threshold ضریب CFAR بزرگ‌تر از "
                            "یک است")
        max_targets = int(H["scalar"](opts["MaxTargets"])) \
            if "MaxTargets" in opts else 10
        if not 1 <= max_targets <= 100:
            raise EvalError("radar: MaxTargets میان 1 و 100 است")

        n_fast, n_pulse = X.shape
        win_f = np.hanning(n_fast).reshape(-1, 1)
        win_s = np.hanning(n_pulse).reshape(1, -1)
        rd = np.fft.fftshift(
            np.fft.fft(np.fft.fft(X * win_f * win_s, axis=0),
                       axis=1), axes=1)
        mag = np.abs(rd)
        # Axes: range from beat frequency, velocity from Doppler.
        fb = np.fft.fftfreq(n_fast, 1.0 / fs)
        ranges = _C * chirp * fb / (2.0 * bw)
        prf = 1.0 / chirp
        fd = np.fft.fftshift(np.fft.fftfreq(n_pulse, 1.0 / prf))
        lam = _C / carrier
        velocities = fd * lam / 2.0
        range_res = _C / (2.0 * bw)
        vel_res = lam / (2.0 * n_pulse * chirp)

        # CA-CFAR with a guard ring; only positive ranges are real.
        power = mag ** 2
        half_r, half_c = 4, 4
        guard = 1
        padded = np.pad(power, ((half_r, half_r), (half_c, half_c)),
                        mode="edge")
        integ = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1))
        integ[1:, 1:] = np.cumsum(np.cumsum(padded, axis=0), axis=1)

        def rect_sum(r0, r1, c0, c1):
            return (integ[r1, c1] - integ[r0, c1]
                    - integ[r1, c0] + integ[r0, c0])

        detections = []
        for i in range(n_fast):
            if ranges[i] <= 0:
                continue
            for j in range(n_pulse):
                pi, pj = i + half_r, j + half_c
                total = rect_sum(pi - half_r, pi + half_r + 1,
                                 pj - half_c, pj + half_c + 1)
                inner = rect_sum(pi - guard, pi + guard + 1,
                                 pj - guard, pj + guard + 1)
                n_train = (2 * half_r + 1) * (2 * half_c + 1) \
                    - (2 * guard + 1) ** 2
                noise = (total - inner) / n_train
                if power[i, j] > alpha * noise \
                        and power[i, j] > 1e-6 * power.max():
                    detections.append((power[i, j], i, j))
        detections.sort(reverse=True)
        # Non-maximum suppression within one resolution cell.
        chosen = []
        for p, i, j in detections:
            if any(abs(i - ci) <= 1 and abs(j - cj) <= 1
                   for _, ci, cj in chosen):
                continue
            chosen.append((p, i, j))
            if len(chosen) >= max_targets:
                break
        ref = mag.max() if mag.size else 1.0
        targets = np.array(
            [[ranges[i], velocities[j],
              20 * math.log10(mag[i, j] / ref) if ref > 0 else 0.0]
             for _, i, j in chosen], dtype=float) \
            if chosen else np.zeros((0, 3))
        map_db = 20 * np.log10(np.maximum(mag, 1e-300)
                               / max(ref, 1e-300))
        fields = ["rangeAxis", "velocityAxis", "rangeResolution",
                  "velocityResolution", "targetCount"]
        row = {
            "rangeAxis": ranges.reshape(-1, 1),
            "velocityAxis": velocities.reshape(1, -1),
            "rangeResolution": num(range_res),
            "velocityResolution": num(vel_res),
            "targetCount": num(len(chosen)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [targets, map_db, info])

    return {"radar": (
        radar,
        "[targets, map, info] = radar(X, fs, bandwidth, chirpTime, "
        "carrier, 'Threshold', a, 'MaxTargets', m)\n"
        "پردازش برد-داپلر رادار FMCW: X ماتریس مختلط سیگنال ضربانی "
        "(نمونهٔ سریع در ردیف، چیرپ در ستون) است؛ FFT پنجره‌دار روی "
        "زمان سریع برد (R = c*T*fb/(2B)) و روی زمان کند سرعت داپلری "
        "(fd = 2v/lambda) می‌دهد و هدف‌ها با CFAR میانگین سلولی با "
        "ضریب a آشکار می‌شوند. targets ردیف‌های [range, velocity, "
        "magnitudeDb] از قوی‌ترین، map نقشهٔ برد-داپلر dB و info "
        "محورها و تفکیک‌پذیری برد و سرعت است.\n"
        "مثال: X = exp(1j*2*pi*(1e5*(0:255)'/1e6 + 50*(0:63)/1e3)); "
        "[targets, map, info] = radar(X, 1e6, 200e6, 1e-3, 24e9)",
        (-1, 3), "بینایی و صوت")}
