"""Phase 305: pyulear, lpc, levinson (AR spectral analysis).

pwelch/periodogram already exist; the autoregressive route was
missing. Autocorrelation is the biased estimate and the
Yule-Walker system is solved by Levinson-Durbin recursion, so
the reflection coefficients stay inside the unit circle and
the AR polynomial is stable by construction.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    multi_out = H["multi_out"]

    def err(msg):
        raise EvalError(msg)

    def vec(name, v, what):
        if text_of(v) is not None:
            err(f"{name}: {what} عددی است، نه رشته")
        a = as_array(v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.size == 0 or min(a.shape) != 1:
            err(f"{name}: {what} بردار ناتهی است")
        a = a.ravel()
        if np.iscomplexobj(a) and np.any(a.imag != 0):
            err(f"{name}: {what} باید حقیقی باشد")
        a = np.real(a).astype(float)
        if not np.all(np.isfinite(a)):
            err(f"{name}: {what} باید متناهی باشد")
        return a

    def order(name, v, what="مرتبهٔ p", lo=0, hi=1000):
        a = vec(name, v, what)
        if a.size != 1:
            err(f"{name}: {what} اسکالر است")
        x = float(a[0])
        if x != int(x) or x < lo or x > hi:
            err(f"{name}: {what} عدد صحیح میان {lo} و {hi} است")
        return int(x)

    def levinson_core(name, r, p):
        """Solve R a = -r[1:] (Toeplitz) by Levinson-Durbin.

        Returns (a_full, e, k): a_full = [1, a1..ap], e the
        prediction-error variance, k reflection coefficients.
        """
        if r[0] <= 0:
            err(f"{name}: r(1) (توان سیگنال) باید مثبت باشد")
        a = np.zeros(0)
        e = float(r[0])
        ks = []
        for m in range(1, p + 1):
            acc = r[m] + (a @ r[m - 1:0:-1] if m > 1 else 0.0)
            k = -acc / e
            if abs(k) >= 1.0:
                err(f"{name}: خودهمبستگی داده‌شده معتبر نیست "
                    "(ضریب بازتاب بیرون دایرهٔ واحد)")
            ks.append(k)
            a = np.concatenate([a + k * a[::-1], [k]]) \
                if m > 1 else np.array([k])
            e *= (1.0 - k * k)
        return np.concatenate([[1.0], a]), e, np.array(ks)

    def autocorr(x, p):
        n = len(x)
        return np.array([np.dot(x[:n - m], x[m:]) / n
                         for m in range(p + 1)])

    def lpc(it, a):
        if len(a) != 2:
            err("lpc دو ورودی می‌خواهد: [a, e] = lpc(x, p)")
        x = vec("lpc", a[0], "سیگنال x")
        p = order("lpc", a[1])
        if p >= len(x):
            err("lpc: مرتبهٔ p از طول سیگنال کمتر است")
        if np.all(x == x[0]):
            err("lpc: سیگنال ثابت پیش‌بینی خطی ندارد "
                "(توان نوسانی صفر)")
        coef, e, _k = levinson_core("lpc", autocorr(x, p), p)
        return multi_out(it, [coef.reshape(1, -1),
                              np.array([[e]])])

    def levinson(it, a):
        if len(a) not in (1, 2):
            err("levinson یک یا دو ورودی می‌خواهد: "
                "[a, e, k] = levinson(r, p)")
        r = vec("levinson", a[0], "خودهمبستگی r")
        p = order("levinson", a[1]) if len(a) == 2 \
            else len(r) - 1
        if p > len(r) - 1:
            err("levinson: p از طول r منهای یک بیشتر نیست")
        coef, e, k = levinson_core("levinson", r, p)
        return multi_out(it, [coef.reshape(1, -1),
                              np.array([[e]]),
                              k.reshape(1, -1) if len(k)
                              else np.zeros((1, 0))])

    def pyulear(it, a):
        if not 2 <= len(a) <= 4:
            err("pyulear دو تا چهار ورودی می‌خواهد: "
                "[pxx, f] = pyulear(x, p, nfft, fs)")
        x = vec("pyulear", a[0], "سیگنال x")
        p = order("pyulear", a[1], lo=1)
        if p >= len(x):
            err("pyulear: مرتبهٔ p از طول سیگنال کمتر است")
        nfft, fs = 512, 1.0
        if len(a) >= 3:
            nfft = order("pyulear", a[2], "nfft", lo=2, hi=1048576)
        if len(a) == 4:
            fa = vec("pyulear", a[3], "fs")
            if fa.size != 1 or not fa[0] > 0:
                err("pyulear: fs نرخ نمونه‌برداری مثبت است")
            fs = float(fa[0])
        if np.all(x == x[0]):
            err("pyulear: سیگنال ثابت چگالی طیفی AR ندارد")
        coef, e, _k = levinson_core("pyulear",
                                    autocorr(x, p), p)
        nf = nfft // 2 + 1
        w = np.pi * np.arange(nf) / (nfft / 2)
        resp = np.exp(-1j * np.outer(w, np.arange(p + 1))) \
            @ coef
        pxx = e / (fs * np.abs(resp) ** 2)
        if nf > 2:
            pxx[1:-1] *= 2.0     # one-sided
        elif nf == 2:
            pass
        f = w / (2 * np.pi) * fs
        return multi_out(it, [pxx.reshape(-1, 1),
                              f.reshape(-1, 1)])

    cat = "سیگنال و FFT"
    return {
        "pyulear": (pyulear,
                    "[pxx, f] = pyulear(x, p, nfft, fs)\n"
                    "چگالی طیفی توان خودرگرسیو مرتبهٔ p به روش "
                    "یول-واکر: pxx یک‌طرفه بر حسب توان بر هرتز "
                    "و f از 0 تا fs/2. برای سیگنال‌های کوتاه و "
                    "طیف‌های تیز از ولش تفکیک‌پذیرتر است. nfft "
                    "پیش‌فرض 512 و fs پیش‌فرض 1.\n"
                    "مثال: t = 0:255; x = sin(2*pi*10*t/256); "
                    "[pxx, f] = pyulear(x, 8, 512, 256)",
                    (-1, 2), cat),
        "lpc": (lpc,
                "[a, e] = lpc(x, p)\n"
                "ضرایب پیش‌بینی خطی مرتبهٔ p: x(n) با "
                "-a(2)x(n-1)-...-a(p+1)x(n-p) پیش‌بینی می‌شود "
                "و e واریانس خطای پیش‌بینی است. حل یول-واکر "
                "با بازگشت لوینسون-دوربین.\n"
                "مثال: [a, e] = lpc([1 0.5 0.25 0.125], 1)",
                (-1, 2), cat),
        "levinson": (levinson,
                     "[a, e, k] = levinson(r, p)\n"
                     "حل دستگاه توپلیتز یول-واکر از بردار "
                     "خودهمبستگی r=[r0 r1 ...]: a ضرایب AR با "
                     "a(1)=1، e واریانس خطا و k ضرایب بازتاب "
                     "(همه درون دایرهٔ واحد برای r معتبر). p "
                     "پیش‌فرض طول r منهای یک.\n"
                     "مثال: [a, e, k] = levinson([1 0.5], 1)",
                     (-1, 3), cat),
    }
