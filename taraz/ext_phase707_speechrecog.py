"""Phase 707: isolated-word speech recognition (speechrecog).

Template matching the classical way: MFCC features (pre-emphasis,
25 ms Hamming frames every 10 ms, 26-channel mel filterbank, log,
DCT-II to 13 coefficients with c0 dropped) are extracted
from the test utterance and from each template row, and dynamic time
warping with a symmetric step pattern scores every template.  The
winning label, all DTW distances and the test feature matrix are
returned.  This is isolated-word recognition against enrolled
templates, not open-vocabulary ASR, and the help says so.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mfcc(x, fs):
        x = np.asarray(x, dtype=float).ravel()
        x = x - x.mean()
        if x.size < 2 or not np.any(x):
            raise EvalError("speechrecog: سیگنال خالی یا سراسر صفر است")
        y = np.append(x[0], x[1:] - 0.97 * x[:-1])
        frame = max(16, int(round(0.025 * fs)))
        hop = max(8, int(round(0.010 * fs)))
        nfft = 1 << int(math.ceil(math.log2(frame)))
        starts = list(range(0, max(1, y.size - frame + 1), hop)) \
            or [0]
        win = np.hamming(frame)
        spec = []
        for st in starts:
            seg = y[st:st + frame]
            if seg.size < frame:
                seg = np.pad(seg, (0, frame - seg.size))
            spec.append(np.abs(np.fft.rfft(seg * win, nfft)) ** 2)
        spec = np.array(spec)                       # frames x bins
        # Mel filterbank, 26 triangular filters 0..fs/2.
        nfil = 26
        mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)
        inv = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
        pts = inv(np.linspace(mel(0.0), mel(fs / 2.0), nfil + 2))
        bins = np.floor((nfft + 1) * pts / fs).astype(int)
        fb = np.zeros((nfil, spec.shape[1]))
        for i in range(nfil):
            lo, mid, hi = bins[i], bins[i + 1], bins[i + 2]
            mid = max(mid, lo + 1)
            hi = max(hi, mid + 1)
            for j in range(lo, min(mid, fb.shape[1])):
                fb[i, j] = (j - lo) / max(mid - lo, 1)
            for j in range(mid, min(hi, fb.shape[1])):
                fb[i, j] = (hi - j) / max(hi - mid, 1)
        energy = np.maximum(spec @ fb.T, 1e-12)
        log_e = np.log(energy)
        # DCT-II to 13 cepstral coefficients.
        n = np.arange(nfil)
        dct = np.cos(np.pi * np.outer(np.arange(13), n + 0.5) / nfil)
        cep = log_e @ dct.T
        return cep[:, 1:]          # drop c0 (overall energy)

    def dtw(A, B):
        na, nb = len(A), len(B)
        cost = np.full((na + 1, nb + 1), np.inf)
        cost[0, 0] = 0.0
        for i in range(1, na + 1):
            d = np.sqrt(np.einsum("ij,ij->i", B - A[i - 1],
                                  B - A[i - 1]))
            for j in range(1, nb + 1):
                cost[i, j] = d[j - 1] + min(cost[i - 1, j],
                                            cost[i, j - 1],
                                            cost[i - 1, j - 1])
        return cost[na, nb] / (na + nb)

    def speechrecog(it, a):
        if len(a) < 3 or len(a) % 2 == 0:
            raise EvalError("speechrecog سه ورودی و گزینه‌های جفت "
                            "نام-مقدار می‌خواهد: [lab, dist, info] = "
                            "speechrecog(x, fs, templates)")
        try:
            x = np.asarray(H["as_array"](a[0]), dtype=float).ravel()
            T = np.asarray(H["as_array"](a[2]), dtype=float)
        except Exception:
            raise EvalError("speechrecog: x و templates باید عددی "
                            "باشند") from None
        fs = float(H["scalar"](a[1]))
        if not np.isfinite(fs) or fs < 1000:
            raise EvalError("speechrecog: fs نرخ نمونه‌برداری دست‌کم "
                            "1000 هرتز است")
        if x.size == 0 or not np.all(np.isfinite(x)):
            raise EvalError("speechrecog: x بردار متناهی ناتهی است")
        if T.ndim != 2 or T.shape[0] == 0 or T.shape[1] == 0 \
                or not np.all(np.isfinite(T)):
            raise EvalError("speechrecog: templates ماتریسی است که هر "
                            "ردیفش موج یک قالب واژه است")
        if x.size > 480000 or T.size > 4800000 or T.shape[0] > 200:
            raise EvalError("speechrecog: اندازهٔ داده از سقف پشتیبانی "
                            "بزرگ‌تر است")
        opts = H["name_value"]("speechrecog", list(a[3:]), ["Labels"])
        if "Labels" in opts:
            labels = np.asarray(H["as_array"](opts["Labels"]),
                                dtype=float).ravel()
            if labels.size != T.shape[0]:
                raise EvalError("speechrecog: شمار Labels باید با شمار "
                                "قالب‌ها برابر باشد")
        else:
            labels = np.arange(1, T.shape[0] + 1, dtype=float)

        feat = mfcc(x, fs)
        dists = []
        for row in T:
            # Trailing zero padding of a template is not speech.
            nz = np.nonzero(np.abs(row) > 0)[0]
            seg = row[:nz[-1] + 1] if nz.size else row
            dists.append(dtw(feat, mfcc(seg, fs)))
        dists = np.array(dists)
        best = int(np.argmin(dists))
        order = np.argsort(dists)
        margin = float(dists[order[1]] - dists[order[0]]) \
            if len(dists) > 1 else float("inf")
        fields = ["features", "frameCount", "margin", "bestIndex"]
        row = {
            "features": feat,
            "frameCount": num(len(feat)),
            "margin": num(margin),
            "bestIndex": num(best + 1),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(labels[best]),
                              dists.reshape(1, -1), info])

    return {"speechrecog": (
        speechrecog,
        "[lab, dist, info] = speechrecog(x, fs, templates, 'Labels', "
        "lab0)\n"
        "بازشناسی واژهٔ منزوی با تطبیق قالب: از x و هر ردیف templates "
        "ویژگی MFCC (پیش‌تأکید، قاب 25ms، بانک فیلتر مل 26 کاناله، "
        "12 ضریب کپسترال بدون c0) گرفته و فاصلهٔ پیچش "
        "زمانی پویا (DTW) هر قالب حساب می‌شود؛ lab برچسب نزدیک‌ترین "
        "قالب، dist همهٔ فاصله‌ها و info ویژگی‌های x و حاشیهٔ برنده "
        "است. این بازشناسی واژهٔ منزوی در برابر قالب‌های ثبت‌شده است، "
        "نه رونویسی گفتار آزاد.\n"
        "مثال: fs = 8000; t = (0:3999)/fs; "
        "T = [sin(2*pi*440*t); sin(2*pi*880*t)]; "
        "[lab, dist] = speechrecog(sin(2*pi*450*t), fs, T)",
        (-1, 3), "بینایی و صوت")}
