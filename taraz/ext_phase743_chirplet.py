"""Phase 743: chirplet (chirplet matching pursuit).

Greedy matching pursuit over Gaussian-windowed chirp atoms
exp(-tau^2/(2 sigma^2)) * exp(i 2 pi (f tau + rate tau^2 / 2)),
tau = t - centre.  For each (rate, centre, sigma) the correlation
over all f is one FFT of the dechirped, windowed residual, so the
dictionary search is exact on the frequency grid.  params rows are
[freqHz, rateHzPerSec, centreSec, sigmaSec, coeffReal, coeffImag];
recon is the real reconstruction sum 2 Re(coeff * atom).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    text_of = H["text_of"]

    def num(v):
        return np.array([[float(v)]])

    def chirplet(it, a):
        if len(a) not in (2, 3):
            raise EvalError("chirplet دو یا سه ورودی می‌خواهد: "
                            "[recon, params, info] = chirplet(x, fs, nAtoms)")
        if text_of(a[0]) is not None:
            raise EvalError("chirplet: x بردار عددی است، نه رشته")
        x = H["as_array"](a[0])
        if not isinstance(x, np.ndarray) or x.ndim != 2 or min(x.shape) != 1 \
                or x.size < 32:
            raise EvalError("chirplet: x بردار سیگنال با دست‌کم 32 نمونه است")
        if np.iscomplexobj(x) and np.any(x.imag != 0):
            raise EvalError("chirplet: x باید حقیقی باشد")
        row_input = x.shape[0] == 1
        x = np.real(x).astype(float).ravel()
        if not np.all(np.isfinite(x)):
            raise EvalError("chirplet: x باید متناهی باشد")
        if len(x) > 65536:
            raise EvalError("chirplet: طول سیگنال بیش از 65536 پشتیبانی نمی‌شود")
        fs = float(H["scalar"](a[1]))
        if fs <= 0:
            raise EvalError("chirplet: fs باید مثبت باشد")
        n_atoms = 3
        if len(a) == 3:
            v = H["scalar"](a[2])
            if v != int(v) or v < 1 or v > 50:
                raise EvalError("chirplet: nAtoms عدد صحیح میان 1 و 50 است")
            n_atoms = int(v)
        n = len(x)
        t = np.arange(n) / fs
        duration = n / fs
        nfft = 1
        while nfft < 4 * n:
            nfft *= 2
        freq_grid = np.fft.rfftfreq(nfft, d=1.0 / fs)
        max_rate = 0.45 * fs / duration
        rates = np.linspace(-max_rate, max_rate, 41)
        centres = np.linspace(0.1, 0.9, 9) * duration
        sigmas = duration * np.array([1 / 16, 1 / 8, 1 / 4, 1 / 2])
        resid = x.copy()
        recon = np.zeros(n)
        params = []
        xn = max(np.linalg.norm(x), 1e-300)
        for _ in range(n_atoms):
            best = None
            for sigma in sigmas:
                for centre in centres:
                    tau = t - centre
                    win = np.exp(-tau ** 2 / (2 * sigma ** 2))
                    atom_norm = np.sqrt(np.sum(win ** 2))
                    if atom_norm == 0:
                        continue
                    base = resid * win
                    for rate in rates:
                        dechirped = base * np.exp(-1j * np.pi * rate * tau ** 2)
                        corr = np.fft.fft(dechirped, nfft)[:len(freq_grid)] \
                            * np.exp(2j * np.pi * freq_grid * centre)
                        # corr[f] = sum resid * conj(win * chirp_f)
                        mag = np.abs(corr)
                        mag[freq_grid < 0.5 / duration] = 0.0
                        mag[freq_grid > 0.48 * fs] = 0.0
                        j = int(np.argmax(mag))
                        score = mag[j] / atom_norm
                        if best is None or score > best[0]:
                            best = (score, freq_grid[j], rate, centre,
                                    sigma, corr[j] / atom_norm ** 2)
            _, f0, rate, centre, sigma, coeff = best
            tau = t - centre
            atom = np.exp(-tau ** 2 / (2 * sigma ** 2)) * np.exp(
                2j * np.pi * (f0 * tau + 0.5 * rate * tau ** 2))
            contrib = 2.0 * np.real(coeff * atom)
            recon = recon + contrib
            resid = resid - contrib
            params.append([f0, rate, centre, sigma,
                           coeff.real, coeff.imag])
            if np.linalg.norm(resid) / xn < 1e-10:
                break
        params = np.array(params)
        fields = ["relResidual", "nAtoms", "atomEnergyRatio"]
        row = {
            "relResidual": num(np.linalg.norm(x - recon) / xn),
            "nAtoms": num(len(params)),
            "atomEnergyRatio": num(1.0 - (np.linalg.norm(resid) / xn) ** 2),
        }
        out = recon.reshape(1, -1) if row_input else recon.reshape(-1, 1)
        return multi_out(it, [out, params, StructArray(fields, [[row]])])

    return {"chirplet": (
        chirplet,
        "[recon, params, info] = chirplet(x, fs, nAtoms)\n"
        "چیرپلت: تعقیب تطابق حریصانه روی اتم‌های چیرپ با پنجرهٔ گاوسی؛ "
        "برای هر نرخ چیرپ و مرکز و پهنا، همبستگی روی همهٔ بسامدها با یک "
        "FFT از باقیماندهٔ دچیرپ‌شده به دست می‌آید، پس جست‌وجوی فرهنگ روی "
        "شبکهٔ بسامد دقیق است. سطرهای params بسامد و نرخ چیرپ (هرتز بر "
        "ثانیه) و مرکز و پهنا و ضریب مختلط هر اتم‌اند و recon بازسازی "
        "حقیقی است.\n"
        "مثال: t = (0:511)/512; x = cos(2*pi*(30*t + 60*t.^2)); "
        "[recon, params, info] = chirplet(x, 512, 1)",
        (-1, 3), "پردازش سیگنال و تصویر")}
