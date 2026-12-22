"""Phase 745: hilbert2 (analytic signal, envelope, instantaneous
frequency).

Stronger than the core hilbert: besides the analytic signal z it
returns the instantaneous amplitude |z|, the unwrapped phase, and
the instantaneous frequency from the phase derivative (Hz with fs,
cycles/sample without), plus amplitude-weighted mean frequency and
bandwidth.  The analytic signal is built in the frequency domain
(negative frequencies zeroed, positive doubled), so real(z) = x
exactly for even and odd lengths.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    text_of = H["text_of"]

    def num(v):
        return np.array([[float(v)]])

    def hilbert2(it, a):
        if len(a) not in (1, 2):
            raise EvalError("hilbert2 یک یا دو ورودی می‌خواهد: "
                            "[z, amp, phase, instFreq, info] = hilbert2(x, fs)")
        if text_of(a[0]) is not None:
            raise EvalError("hilbert2: x بردار عددی است، نه رشته")
        x = H["as_array"](a[0])
        if not isinstance(x, np.ndarray) or x.ndim != 2 or min(x.shape) != 1 \
                or x.size < 4:
            raise EvalError("hilbert2: x بردار سیگنال با دست‌کم 4 نمونه است")
        if np.iscomplexobj(x) and np.any(x.imag != 0):
            raise EvalError("hilbert2: x باید حقیقی باشد")
        row_input = x.shape[0] == 1
        x = np.real(x).astype(float).ravel()
        if not np.all(np.isfinite(x)):
            raise EvalError("hilbert2: x باید متناهی باشد")
        if len(x) > 1000000:
            raise EvalError("hilbert2: طول سیگنال بیش از 1000000 پشتیبانی نمی‌شود")
        fs = 1.0
        if len(a) == 2:
            fs = float(H["scalar"](a[1]))
            if fs <= 0:
                raise EvalError("hilbert2: fs باید مثبت باشد")
        n = len(x)
        X = np.fft.fft(x)
        h = np.zeros(n)
        h[0] = 1.0
        if n % 2 == 0:
            h[n // 2] = 1.0
            h[1:n // 2] = 2.0
        else:
            h[1:(n + 1) // 2] = 2.0
        z = np.fft.ifft(X * h)
        amp = np.abs(z)
        phase = np.unwrap(np.angle(z))
        inst = np.empty(n)
        inst[1:] = np.diff(phase) * fs / (2 * np.pi)
        inst[0] = inst[1]
        w = amp ** 2
        wsum = max(np.sum(w), 1e-300)
        mean_freq = float(np.sum(w * inst) / wsum)
        bandwidth = float(np.sqrt(np.sum(w * (inst - mean_freq) ** 2) / wsum))
        fields = ["meanFreq", "bandwidth", "energy", "maxAmp"]
        row = {
            "meanFreq": num(mean_freq),
            "bandwidth": num(bandwidth),
            "energy": num(np.sum(x ** 2)),
            "maxAmp": num(np.max(amp)),
        }

        def orient(v):
            return v.reshape(1, -1) if row_input else v.reshape(-1, 1)

        return multi_out(it, [orient(z), orient(amp), orient(phase),
                              orient(inst), StructArray(fields, [[row]])])

    return {"hilbert2": (
        hilbert2,
        "[z, amp, phase, instFreq, info] = hilbert2(x, fs)\n"
        "هیلبرت و دامنهٔ آنی: سیگنال تحلیلی z (بخش حقیقی‌اش دقیقاً x)، "
        "دامنهٔ آنی amp، فاز بازشده و بسامد آنی از مشتق فاز برحسب هرتز "
        "با fs؛ ساخت در حوزهٔ بسامد با صفرکردن بسامدهای منفی و دوبرابر "
        "کردن مثبت‌هاست. info میانگین بسامد وزن‌دار با دامنه و پهنای "
        "باند را دارد. گونهٔ قوی‌تر hilbert هسته است.\n"
        "مثال: t = (0:255)/256; x = cos(2*pi*16*t); "
        "[z, amp, phase, instFreq, info] = hilbert2(x, 256)",
        (-1, 5), "پردازش سیگنال و تصویر")}
