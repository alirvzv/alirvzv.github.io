"""Phase 740: emd (empirical mode decomposition).

Huang sifting: cubic-spline upper/lower envelopes through the local
extrema (natural spline, extrema mirrored at both ends against
boundary swing), subtract the envelope mean until the standard
deviation between successive sifts drops below 0.2.  Modes are
peeled off until the residue has fewer than two extrema.  The sum
of modes plus residue reproduces x exactly.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    text_of = H["text_of"]

    def num(v):
        return np.array([[float(v)]])

    def spline_eval(xs, ys, xq):
        # Natural cubic spline through (xs, ys), evaluated at xq.
        n = len(xs)
        if n == 2:
            return np.interp(xq, xs, ys)
        h = np.diff(xs)
        # Tridiagonal system for second derivatives (Thomas algorithm).
        a_ = np.zeros(n); b_ = np.ones(n); c_ = np.zeros(n); d_ = np.zeros(n)
        b_[0] = b_[-1] = 1.0
        for i in range(1, n - 1):
            a_[i] = h[i - 1]
            b_[i] = 2 * (h[i - 1] + h[i])
            c_[i] = h[i]
            d_[i] = 6 * ((ys[i + 1] - ys[i]) / h[i]
                         - (ys[i] - ys[i - 1]) / h[i - 1])
        for i in range(1, n):
            w = a_[i] / b_[i - 1]
            b_[i] -= w * c_[i - 1]
            d_[i] -= w * d_[i - 1]
        m = np.zeros(n)
        for i in range(n - 2, -1, -1):
            m[i] = (d_[i] - c_[i] * m[i + 1]) / b_[i]
        idx = np.clip(np.searchsorted(xs, xq) - 1, 0, n - 2)
        hh = h[idx]
        A = (xs[idx + 1] - xq) / hh
        B = (xq - xs[idx]) / hh
        return (A * ys[idx] + B * ys[idx + 1]
                + ((A ** 3 - A) * m[idx] + (B ** 3 - B) * m[idx + 1])
                * hh ** 2 / 6)

    def envelope(idx, vals, n):
        # Mirror the two outermost extrema about each end.
        if len(idx) >= 2:
            left_x = -idx[1:3][::-1]
            left_y = vals[1:3][::-1]
            right_x = 2 * (n - 1) - idx[-3:-1][::-1]
            right_y = vals[-3:-1][::-1]
            xs = np.concatenate([left_x, idx, right_x]).astype(float)
            ys = np.concatenate([left_y, vals, right_y])
        else:
            xs, ys = idx.astype(float), vals
        return spline_eval(xs, ys, np.arange(n, dtype=float))

    def extrema(h):
        d = np.diff(h)
        # Treat flat stretches by their first index.
        s = np.sign(d)
        for i in range(1, len(s)):
            if s[i] == 0:
                s[i] = s[i - 1]
        turn = np.nonzero(np.diff(s) != 0)[0] + 1
        maxima = turn[s[turn - 1] > 0]
        minima = turn[s[turn - 1] < 0]
        return maxima, minima

    def emd(it, a):
        if len(a) not in (1, 2):
            raise EvalError("emd یک یا دو ورودی می‌خواهد: "
                            "[imfs, residue, info] = emd(x, maxImf)")
        if text_of(a[0]) is not None:
            raise EvalError("emd: x بردار عددی است، نه رشته")
        x = H["as_array"](a[0])
        if not isinstance(x, np.ndarray) or x.ndim != 2 or min(x.shape) != 1 \
                or x.size < 8:
            raise EvalError("emd: x بردار سیگنال با دست‌کم 8 نمونه است")
        if np.iscomplexobj(x) and np.any(x.imag != 0):
            raise EvalError("emd: x باید حقیقی باشد")
        row_input = x.shape[0] == 1
        x = np.real(x).astype(float).ravel()
        if not np.all(np.isfinite(x)):
            raise EvalError("emd: x باید متناهی باشد")
        if len(x) > 200000:
            raise EvalError("emd: طول سیگنال بیش از 200000 پشتیبانی نمی‌شود")
        max_imf = 10
        if len(a) == 2:
            v = H["scalar"](a[1])
            if v != int(v) or v < 1 or v > 50:
                raise EvalError("emd: maxImf عدد صحیح میان 1 و 50 است")
            max_imf = int(v)
        n = len(x)
        residue = x.copy()
        modes = []
        for _ in range(max_imf):
            maxima, minima = extrema(residue)
            if len(maxima) + len(minima) < 3:
                break
            h = residue.copy()
            for _sift in range(100):
                mx, mn = extrema(h)
                if len(mx) < 2 or len(mn) < 2:
                    break
                mean_env = 0.5 * (envelope(mx, h[mx], n)
                                  + envelope(mn, h[mn], n))
                new = h - mean_env
                sd = np.sum((h - new) ** 2) / max(np.sum(h ** 2), 1e-300)
                h = new
                if sd < 0.2:
                    break
            modes.append(h)
            residue = residue - h
        imfs = np.array(modes) if modes else np.zeros((0, n))
        energies = np.sum(imfs ** 2, axis=1) if modes else np.zeros(0)
        total = max(np.sum(x ** 2), 1e-300)
        # Orthogonality index: cross-energy share (Huang).
        oi = 0.0
        if len(modes) > 1:
            cross = 0.0
            for i in range(len(modes)):
                for j in range(i + 1, len(modes)):
                    cross += abs(float(modes[i] @ modes[j]))
            oi = cross / total
        fields = ["nImf", "imfEnergyRatio", "residueEnergyRatio",
                  "orthogonalityIndex"]
        row = {
            "nImf": num(len(modes)),
            "imfEnergyRatio": (energies / total).reshape(1, -1),
            "residueEnergyRatio": num(np.sum(residue ** 2) / total),
            "orthogonalityIndex": num(oi),
        }
        out_res = residue.reshape(1, -1) if row_input else residue.reshape(-1, 1)
        return multi_out(it, [imfs, out_res, StructArray(fields, [[row]])])

    return {"emd": (
        emd,
        "[imfs, residue, info] = emd(x, maxImf)\n"
        "تجزیهٔ مد تجربی هوانگ: غربال‌کردن با پوش‌های اسپلاین مکعبی از "
        "اکسترمم‌های محلی (با آینه‌کردن دوسر) تا انحراف میان دو غربال "
        "پیاپی زیر 0.2 شود؛ هر مد جدا می‌شود تا باقیمانده کمتر از سه "
        "اکسترمم داشته باشد. سطرهای imfs مدها هستند و جمع مدها و "
        "باقیمانده دقیقاً x است. info سهم انرژی هر مد را دارد.\n"
        "مثال: t = (0:255)/256; x = sin(2*pi*4*t) + 0.5*sin(2*pi*32*t); "
        "[imfs, residue, info] = emd(x, 5)",
        (-1, 3), "پردازش سیگنال و تصویر")}
