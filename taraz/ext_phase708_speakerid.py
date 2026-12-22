"""Phase 708: speaker identification (speakerid).

Each enrolled speaker contributes one waveform row; an embedding of
MFCC means and standard deviations (plus log fundamental frequency
from autocorrelation) is built for every row and for the test signal,
and cosine similarity in the z-scored embedding space ranks the
speakers.  F0 is estimated by normalised autocorrelation with
parabolic peak interpolation, restricted to 50-400 Hz.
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
            raise EvalError("speakerid: سیگنال خالی یا سراسر صفر است")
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
        spec = np.array(spec)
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
        log_e = np.log(np.maximum(spec @ fb.T, 1e-12))
        n = np.arange(nfil)
        dct = np.cos(np.pi * np.outer(np.arange(13), n + 0.5) / nfil)
        return log_e @ dct.T

    def f0(x, fs):
        x = np.asarray(x, dtype=float).ravel()
        x = x - x.mean()
        if x.size < 4 or not np.any(x):
            return 0.0
        nfft = 1 << int(math.ceil(math.log2(2 * x.size)))
        spec = np.fft.rfft(x, nfft)
        ac = np.fft.irfft(spec * np.conj(spec), nfft)[:x.size]
        if ac[0] <= 0:
            return 0.0
        ac = ac / ac[0]
        lo = max(1, int(fs / 400.0))
        hi = min(x.size - 2, int(fs / 50.0))
        if hi <= lo:
            return 0.0
        lag = lo + int(np.argmax(ac[lo:hi + 1]))
        if ac[lag] < 0.3:
            return 0.0
        # Parabolic interpolation of the autocorrelation peak.
        denom = ac[lag - 1] - 2 * ac[lag] + ac[lag + 1]
        off = 0.5 * (ac[lag - 1] - ac[lag + 1]) / denom \
            if denom != 0 else 0.0
        return fs / (lag + np.clip(off, -1, 1))

    def embed(x, fs):
        cep = mfcc(x, fs)
        pitch = f0(x, fs)
        return np.concatenate([cep.mean(axis=0), cep.std(axis=0),
                               [math.log(pitch) if pitch > 0 else 0.0]])

    def speakerid(it, a):
        if len(a) < 3 or len(a) % 2 == 0:
            raise EvalError("speakerid سه ورودی و گزینه‌های جفت "
                            "نام-مقدار می‌خواهد: [lab, scores, info] = "
                            "speakerid(x, fs, enroll)")
        try:
            x = np.asarray(H["as_array"](a[0]), dtype=float).ravel()
            E = np.asarray(H["as_array"](a[2]), dtype=float)
        except Exception:
            raise EvalError("speakerid: x و enroll باید عددی باشند") \
                from None
        fs = float(H["scalar"](a[1]))
        if not np.isfinite(fs) or fs < 1000:
            raise EvalError("speakerid: fs نرخ نمونه‌برداری دست‌کم "
                            "1000 هرتز است")
        if x.size == 0 or not np.all(np.isfinite(x)):
            raise EvalError("speakerid: x بردار متناهی ناتهی است")
        if E.ndim != 2 or E.shape[0] == 0 or E.shape[1] == 0 \
                or not np.all(np.isfinite(E)):
            raise EvalError("speakerid: enroll ماتریسی است که هر "
                            "ردیفش موج یک گویندهٔ ثبت‌شده است")
        if x.size > 480000 or E.size > 4800000 or E.shape[0] > 200:
            raise EvalError("speakerid: اندازهٔ داده از سقف پشتیبانی "
                            "بزرگ‌تر است")
        opts = H["name_value"]("speakerid", list(a[3:]), ["Labels"])
        if "Labels" in opts:
            labels = np.asarray(H["as_array"](opts["Labels"]),
                                dtype=float).ravel()
            if labels.size != E.shape[0]:
                raise EvalError("speakerid: شمار Labels باید با شمار "
                                "گوینده‌ها برابر باشد")
        else:
            labels = np.arange(1, E.shape[0] + 1, dtype=float)

        emb = []
        pitches = []
        for row in E:
            nz = np.nonzero(np.abs(row) > 0)[0]
            seg = row[:nz[-1] + 1] if nz.size else row
            emb.append(embed(seg, fs))
            pitches.append(f0(seg, fs))
        emb = np.array(emb)
        test = embed(x, fs)
        # Z-score across enrolled speakers so no dimension dominates
        # merely by its units; a lone speaker keeps raw scales.
        if emb.shape[0] > 1:
            mu = emb.mean(axis=0)
            sd = emb.std(axis=0)
            sd = np.where(sd > 1e-12, sd, 1.0)
            emb_z = (emb - mu) / sd
            test_z = (test - mu) / sd
        else:
            emb_z, test_z = emb, test
        denom = np.linalg.norm(emb_z, axis=1) * np.linalg.norm(test_z)
        scores = np.where(denom > 0,
                          (emb_z @ test_z) / np.maximum(denom, 1e-300),
                          -1.0)
        best = int(np.argmax(scores))
        fields = ["embedding", "pitchHz", "enrollPitchHz", "bestIndex"]
        row = {
            "embedding": test.reshape(1, -1),
            "pitchHz": num(f0(x, fs)),
            "enrollPitchHz": np.array([pitches], dtype=float),
            "bestIndex": num(best + 1),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(labels[best]),
                              scores.reshape(1, -1), info])

    return {"speakerid": (
        speakerid,
        "[lab, scores, info] = speakerid(x, fs, enroll, 'Labels', "
        "lab0)\n"
        "شناسایی گوینده: از x و هر ردیف enroll (موج یک گوینده) "
        "جاسازی میانگین و انحراف معیار MFCC به‌همراه لگاریتم بسامد "
        "پایه ساخته و شباهت کسینوسی در فضای استانداردشده گوینده‌ها را "
        "رتبه‌بندی می‌کند؛ lab برچسب بهترین، scores همهٔ شباهت‌ها و "
        "info جاسازی و بسامد پایهٔ آزمون و ثبت‌شده‌ها (خودهمبستگی "
        "نرمال‌شده، 50 تا 400 هرتز) است.\n"
        "مثال: fs = 8000; t = (0:7999)/fs; "
        "E = [sin(2*pi*120*t)+0.5*sin(2*pi*240*t); "
        "sin(2*pi*220*t)+0.5*sin(2*pi*440*t)]; "
        "[lab, scores] = speakerid(sin(2*pi*125*t)"
        "+0.5*sin(2*pi*250*t), fs, E)",
        (-1, 3), "بینایی و صوت")}
