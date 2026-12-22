"""Phase 713: array beamforming (beamforming).

Uniform linear array, channels in rows.  Delay-and-sum steering uses
exact fractional delays through FFT phase shifts (no interpolation
error), and MVDR weights come from the sample covariance with
diagonal loading, applied in the frequency domain per bin.  The
beampattern -- response versus angle for a plane wave at the design
frequency, normalised to 0 dB at its peak -- and the steering weights
are reported alongside the beamformed output.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def beamforming(it, a):
        if len(a) < 4 or len(a) % 2 != 0:
            raise EvalError("beamforming چهار ورودی و گزینه‌های جفت "
                            "نام-مقدار می‌خواهد: [y, pattern, info] = "
                            "beamforming(X, fs, spacing, angle, "
                            "'Method', 'mvdr')")
        try:
            X = np.asarray(H["as_array"](a[0]), dtype=float)
        except Exception:
            raise EvalError("beamforming: X باید ماتریس عددی باشد") \
                from None
        if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 16 \
                or not np.all(np.isfinite(X)):
            raise EvalError("beamforming: X ماتریس کانال×نمونه با "
                            "دست‌کم 2 کانال و 16 نمونهٔ متناهی است")
        if X.size > 4000000:
            raise EvalError("beamforming: داده از سقف 4 میلیون مقدار "
                            "بزرگ‌تر است")
        fs = float(H["scalar"](a[1]))
        spacing = float(H["scalar"](a[2]))
        angle = float(H["scalar"](a[3]))
        if not np.isfinite(fs) or fs <= 0:
            raise EvalError("beamforming: fs نرخ نمونه‌برداری مثبت "
                            "است")
        if not np.isfinite(spacing) or spacing <= 0:
            raise EvalError("beamforming: spacing فاصلهٔ میکروفون‌ها "
                            "مثبت است")
        if not np.isfinite(angle) or not -90 <= angle <= 90:
            raise EvalError("beamforming: angle زاویهٔ هدایت میان "
                            "-90 و 90 درجه از عمود آرایه است")
        opts = H["name_value"]("beamforming", list(a[4:]),
                               ["Method", "SoundSpeed", "Frequency",
                                "Loading"])
        method = H["text_of"](opts["Method"]) \
            if "Method" in opts else "das"
        if method is None or method.strip().lower() not in ("das",
                                                            "mvdr"):
            raise EvalError("beamforming: Method یکی از 'das' و "
                            "'mvdr' است")
        method = method.strip().lower()
        c = float(H["scalar"](opts["SoundSpeed"])) \
            if "SoundSpeed" in opts else 343.0
        if not np.isfinite(c) or c <= 0:
            raise EvalError("beamforming: SoundSpeed مثبت است")
        loading = float(H["scalar"](opts["Loading"])) \
            if "Loading" in opts else 0.01
        if not np.isfinite(loading) or loading < 0:
            raise EvalError("beamforming: Loading نامنفی است")

        m, n = X.shape
        delays = np.arange(m) * spacing * math.sin(
            math.radians(angle)) / c          # seconds, per channel
        freqs = np.fft.rfftfreq(n, 1.0 / fs)
        spec = np.fft.rfft(X, axis=1)         # channels x bins
        # Channel m receives a steered plane wave delayed by
        # delays[m], so its spectrum carries exp(-j w delays[m]);
        # advancing by exp(+j w delays[m]) aligns the channels.
        advance = np.exp(2j * math.pi * np.outer(delays, freqs))
        if "Frequency" in opts:
            f_design = float(H["scalar"](opts["Frequency"]))
            if not np.isfinite(f_design) or not 0 < f_design < fs / 2:
                raise EvalError("beamforming: Frequency میان 0 و "
                                "fs/2 است")
        else:
            f_design = float(freqs[int(np.argmax(
                np.mean(np.abs(spec) ** 2, axis=0)))])
        # Steering vector a(theta) at the design frequency, and the
        # DAS weights w = a(angle)/m so w^H a(theta) peaks at angle.
        a_design = np.exp(-2j * math.pi * f_design * delays)
        if method == "das":
            out_spec = np.sum(advance * spec, axis=0) / m
            w_design = a_design / m
        else:
            if m > 32:
                raise EvalError("beamforming: روش mvdr حداکثر 32 "
                                "کانال پشتیبانی می‌کند")
            # Frequency-domain MVDR over STFT frames: R(f) is the
            # covariance across frames at each bin, weights obey
            # w^H a(theta) = 1 (distortionless in the look direction).
            frame = 512
            while frame > n and frame > 64:
                frame //= 2
            hop = frame // 4
            win = np.hanning(frame + 1)[:-1]
            pad = frame
            Xp = np.pad(X, ((0, 0), (pad, pad)))
            starts = list(range(0, Xp.shape[1] - frame + 1, hop))
            # frames x channels x bins
            S = np.array([np.fft.rfft(Xp[:, s:s + frame] * win,
                                      axis=1) for s in starts])
            fbins = np.fft.rfftfreq(frame, 1.0 / fs)
            out_frames = np.zeros((len(starts), S.shape[2]),
                                  dtype=complex)
            w_design = a_design / m
            design_bin = int(np.argmin(np.abs(fbins - f_design)))
            for b in range(S.shape[2]):
                snaps = S[:, :, b]              # frames x channels
                R = snaps.T @ snaps.conj() / len(starts)
                R = R + loading * np.trace(R).real / m * np.eye(m) \
                    + 1e-12 * np.eye(m)
                dvec = np.exp(-2j * math.pi * fbins[b] * delays)
                try:
                    Rinv_d = np.linalg.solve(R, dvec)
                except np.linalg.LinAlgError:
                    Rinv_d = dvec
                denom = np.vdot(dvec, Rinv_d)
                wgt = Rinv_d / denom if abs(denom) > 1e-300 \
                    else dvec / m
                out_frames[:, b] = snaps @ np.conj(wgt)
                if b == design_bin:
                    w_design = wgt
            y_full = np.zeros(Xp.shape[1])
            norm = np.zeros(Xp.shape[1])
            for i, s in enumerate(starts):
                y_full[s:s + frame] += np.fft.irfft(
                    out_frames[i], frame) * win
                norm[s:s + frame] += win ** 2
            y_full = np.where(norm > 1e-12,
                              y_full / np.maximum(norm, 1e-12), 0.0)
            y = y_full[pad:pad + n]
            out_spec = None
        if out_spec is not None:
            y = np.fft.irfft(out_spec, n)

        angles = np.arange(-90, 91, dtype=float)
        # Beampattern of the design weights at the design frequency.
        resp = []
        for ang in angles:
            dvec = np.exp(-2j * math.pi * f_design * np.arange(m)
                          * spacing * math.sin(math.radians(ang)) / c)
            resp.append(abs(np.vdot(w_design, dvec)))
        resp = np.array(resp)
        pattern_db = 20 * np.log10(np.maximum(resp, 1e-12)
                                   / max(resp.max(), 1e-12))
        peak_angle = float(angles[int(np.argmax(resp))])
        fields = ["angles", "weights", "peakAngleDeg",
                  "designFrequencyHz", "method"]
        row = {
            "angles": angles.reshape(1, -1),
            "weights": np.column_stack([w_design.real,
                                        w_design.imag]),
            "peakAngleDeg": num(peak_angle),
            "designFrequencyHz": num(f_design),
            "method": method,
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [y.reshape(-1, 1),
                              pattern_db.reshape(1, -1), info])

    return {"beamforming": (
        beamforming,
        "[y, pattern, info] = beamforming(X, fs, spacing, angle, "
        "'Method', 'das'|'mvdr', 'SoundSpeed', c, 'Frequency', f)\n"
        "شکل‌دهی پرتو آرایهٔ خطی یکنواخت: ردیف‌های X کانال‌ها، spacing "
        "فاصلهٔ میکروفون‌ها و angle زاویهٔ هدایت از عمود آرایه است. "
        "روش das تأخیر کسری دقیق با شیفت فاز FFT و روش mvdr وزن‌های "
        "کمینه‌واریانس با بارگذاری قطری در حوزهٔ بسامد است؛ pattern "
        "پاسخ پرتو بر حسب dB روی زاویه‌های -90 تا 90 در بسامد طراحی "
        "(قله 0dB) و info زاویهٔ قله و وزن‌ها را دارد.\n"
        "مثال: fs = 16000; t = (0:1599)/fs; tau = 0.05*sin(pi/6)/343; "
        "X = sin(2*pi*1000*(t - (0:3)'*tau)); "
        "[y, pattern, info] = beamforming(X, fs, 0.05, 30)",
        (-1, 3), "بینایی و صوت")}
