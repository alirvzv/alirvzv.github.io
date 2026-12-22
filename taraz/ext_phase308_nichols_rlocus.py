"""Phase 308: nichols and rlocus.

bode/nyquist/margin exist (phase 180); the Nichols chart data
and the root locus were missing. nichols returns magnitude in
dB against phase in degrees (the chart coordinates); rlocus
returns closed-loop poles of 1 + k*G(s) = 0 for each gain,
roots of den + k*num with degree alignment.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def err(msg):
        raise EvalError(msg)

    def poly(name, v):
        arr = H["as_array"](v)
        if isinstance(arr, str) or arr.ndim != 2 \
                or min(arr.shape) != 1 or arr.size == 0:
            err(f"{name}: بردار ضرایب چندجمله‌ای است")
        if np.iscomplexobj(arr) or not np.all(np.isfinite(arr)):
            err(f"{name}: ضرایب حقیقی و متناهی‌اند")
        p = arr.ravel().astype(float)
        nz = np.nonzero(p)[0]
        return p[nz[0]:] if len(nz) else np.array([0.0])

    def parse_sys(name, a):
        if a and isinstance(a[0], StructArray):
            s = a[0]
            if s.size != 1 or "Numerator" not in s.fields \
                    or "Denominator" not in s.fields:
                err(f"{name}: سامانه ساختار tf است: "
                    "sys = tf(num, den)")
            d = s.data[0][0]
            return (poly(name, d["Numerator"]),
                    poly(name, d["Denominator"]), a[1:])
        if len(a) >= 2:
            return poly(name, a[0]), poly(name, a[1]), a[2:]
        err(f"{name}: سامانه می‌خواهد: {name}(tf(num, den)) "
            f"یا {name}(num, den)")

    def nichols(it, a):
        num, den, rest = parse_sys("nichols", a)
        if np.all(den == 0):
            err("nichols: مخرج صفر است")
        if len(rest) > 1:
            err("nichols(sys) یا nichols(sys, w)")
        if rest:
            arr = H["as_array"](rest[0])
            if isinstance(arr, str) or arr.ndim != 2 \
                    or min(arr.shape) != 1 or arr.size == 0:
                err("nichols: w بردار فرکانس (rad/s) است")
            w = arr.ravel().astype(float)
            if not np.all(np.isfinite(w)) or np.any(w < 0):
                err("nichols: فرکانس‌ها نامنفی و متناهی‌اند")
        else:
            w = np.logspace(-3, 3, 601)
        s = 1j * w
        g = np.polyval(num, s) / np.polyval(den, s)
        magdb = 20 * np.log10(np.maximum(np.abs(g), 1e-300))
        phase = np.degrees(np.unwrap(np.angle(g)))
        return H["multi_out"](it, [magdb.reshape(-1, 1),
                                   phase.reshape(-1, 1),
                                   w.reshape(-1, 1)])

    def rlocus(it, a):
        num, den, rest = parse_sys("rlocus", a)
        if np.all(den == 0):
            err("rlocus: مخرج صفر است")
        if len(num) > len(den):
            err("rlocus: سامانه ناسره است (درجهٔ صورت از "
                "مخرج بیشتر)")
        if len(rest) > 1:
            err("rlocus(sys) یا rlocus(sys, k)")
        if rest:
            arr = H["as_array"](rest[0])
            if isinstance(arr, str) or arr.ndim != 2 \
                    or min(arr.shape) != 1 or arr.size == 0:
                err("rlocus: k بردار بهره‌هاست")
            if np.iscomplexobj(arr):
                err("rlocus: k حقیقی است")
            k = arr.ravel().astype(float)
            if not np.all(np.isfinite(k)):
                err("rlocus: k متناهی است")
        else:
            k = np.concatenate([[0.0],
                                np.logspace(-3, 3, 200)])
        n = len(den) - 1
        if n == 0:
            err("rlocus: سامانه قطب ندارد (مخرج ثابت)")
        num_pad = np.pad(num, (len(den) - len(num), 0))
        r = np.empty((n, len(k)), dtype=complex)
        for j, gain in enumerate(k):
            char = den + gain * num_pad
            # Leading coefficient can vanish for special gains;
            # roots() handles the degree drop, pad with Inf.
            roots = np.roots(char)
            if len(roots) < n:
                roots = np.concatenate(
                    [roots, np.full(n - len(roots), np.inf)])
            r[:, j] = roots
        return H["multi_out"](it, [r, k.reshape(1, -1)])

    cat = "کنترل و سیستم"
    return {
        "nichols": (nichols,
                    "[magdb, phase, w] = nichols(sys)  یا  "
                    "nichols(sys, w)\n"
                    "دادهٔ نمودار نیکولز: اندازهٔ حلقهٔ باز بر "
                    "حسب dB در برابر فاز بر حسب درجه (پیوسته) "
                    "در فرکانس‌های w؛ نزدیکی منحنی به نقطهٔ "
                    "(-180, 0dB) حاشیه‌های پایداری را نشان "
                    "می‌دهد.\n"
                    "مثال: [magdb, phase, w] = nichols("
                    "tf(1, [1 1]), [0.1 1 10])",
                    (-1, 3), cat),
        "rlocus": (rlocus,
                   "[r, k] = rlocus(sys)  یا  rlocus(sys, k)\n"
                   "مکان ریشه: قطب‌های حلقهٔ بستهٔ 1+k*G(s)=0 "
                   "برای هر بهرهٔ k؛ هر ستون r قطب‌های یک بهره "
                   "و سطر k همان بهره‌هاست. بی‌ k شبکهٔ "
                   "لگاریتمی 0 و 1e-3 تا 1e3.\n"
                   "مثال: [r, k] = rlocus(tf(1, [1 1 0]), "
                   "[0 1 4])",
                   (-1, 2), cat),
    }
