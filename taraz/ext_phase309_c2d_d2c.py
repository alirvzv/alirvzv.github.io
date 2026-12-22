"""Phase 309: c2d and d2c (continuous/discrete conversion).

lsim exists (phase 179) but converting the system itself was
missing. c2d discretises a tf struct with zero-order hold
(default), first-order hold, impulse invariance or Tustin;
d2c inverts it. Both return a tf struct (Numerator/
Denominator/Ts), Ts > 0 marking discrete time.
"""
from scipy import signal as _signal
from scipy.linalg import expm as _expm, logm as _logm


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    text_of = H["text_of"]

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

    def parse(name, a):
        """(num, den, ts_in, rest) from tf struct or pair."""
        if a and isinstance(a[0], StructArray):
            s = a[0]
            if s.size != 1 or "Numerator" not in s.fields \
                    or "Denominator" not in s.fields:
                err(f"{name}: سامانه ساختار tf است: "
                    "sys = tf(num, den)")
            d = s.data[0][0]
            ts = float(np.asarray(d["Ts"]).ravel()[0]) \
                if "Ts" in s.fields else 0.0
            return (poly(name, d["Numerator"]),
                    poly(name, d["Denominator"]), ts, a[1:])
        if len(a) >= 2:
            return poly(name, a[0]), poly(name, a[1]), None, a[2:]
        err(f"{name}: سامانه می‌خواهد: {name}(tf(num, den), Ts)")

    def make_struct(num, den, ts):
        return StructArray(
            ["Numerator", "Denominator", "Ts"],
            [[{"Numerator": np.asarray(num, float).reshape(1, -1),
               "Denominator": np.asarray(den, float)
               .reshape(1, -1),
               "Ts": np.array([[float(ts)]])}]])

    def parse_ts_method(name, rest, ts_in):
        ts, method = None, "zoh"
        for opt in rest:
            t = text_of(opt)
            if t is not None:
                t = t.strip().lower()
                if t not in ("zoh", "foh", "impulse", "tustin"):
                    err(f"{name}: روش یکی از 'zoh' و 'foh' و "
                        "'impulse' و 'tustin' است")
                method = t
            else:
                if ts is not None:
                    err(f"{name}: Ts یک بار داده می‌شود")
                ts = float(H["scalar"](opt))
        if ts is None:
            ts = ts_in
        if ts is None or not ts > 0:
            err(f"{name}: دورهٔ نمونه‌برداری Ts مثبت لازم است")
        return ts, method

    def check(name, num, den):
        if np.all(den == 0):
            err(f"{name}: مخرج صفر است")
        if len(num) > len(den):
            err(f"{name}: سامانه ناسره است (درجهٔ صورت از "
                "مخرج بیشتر)")

    def c2d(it, a):
        num, den, ts_in, rest = parse("c2d", a)
        check("c2d", num, den)
        if ts_in:
            err("c2d: سامانه از پیش گسسته است (Ts>0)؛ برای "
                "وارون d2c به کار می‌رود")
        ts, method = parse_ts_method("c2d", rest, None)
        try:
            dnum, dden, _ = _signal.cont2discrete(
                (num, den), ts, method=method)
        except (ValueError, np.linalg.LinAlgError) as exc:
            err(f"c2d: گسسته‌سازی شدنی نیست ({exc})")
        return make_struct(np.asarray(dnum, float).ravel(),
                           np.asarray(dden, float).ravel(), ts)

    def d2c(it, a):
        num, den, ts_in, rest = parse("d2c", a)
        check("d2c", num, den)
        ts, method = parse_ts_method("d2c", rest, ts_in)
        if method not in ("zoh", "tustin"):
            err("d2c: فقط 'zoh' و 'tustin' وارون‌پذیرند؛ "
                f"'{method}' نه")
        if method == "tustin":
            # z = (1 + s Ts/2)/(1 - s Ts/2); substitute and
            # clear (1 - s Ts/2)^n denominators.
            n = len(den) - 1
            num_pad = np.pad(num, (len(den) - len(num), 0))

            def subst(poly_z):
                out = np.zeros(n + 1)
                for j, coef in enumerate(poly_z):
                    power = n - j
                    # coef * (1+u)^power * (1-u)^(n-power),
                    # u = s Ts/2; coefficients in s ascending.
                    term = np.array([1.0])
                    for _ in range(power):
                        term = np.convolve(term, [1.0, ts / 2])
                    for _ in range(n - power):
                        term = np.convolve(term, [1.0, -ts / 2])
                    out[:len(term)] += coef * term
                return out[::-1]  # descending in s

            cnum, cden = subst(num_pad), subst(den)
            # Trim common leading zeros of the numerator.
            nz = np.nonzero(np.abs(cnum) > 1e-14
                            * max(1.0, np.max(np.abs(cnum))))[0]
            cnum = cnum[nz[0]:] if len(nz) else np.array([0.0])
            return make_struct(cnum / cden[0], cden / cden[0],
                               0.0)
        # zoh: state space, A = logm(Ad)/Ts, Phi B = Bd with
        # Phi = int_0^Ts e^{A t} dt from an augmented expm.
        n = len(den) - 1
        if n == 0:
            return make_struct(num / den[0], np.array([1.0]),
                               0.0)
        acoef = den / den[0]
        bcoef = np.zeros(n + 1)
        bcoef[n + 1 - len(num):] = num / den[0]
        D = bcoef[0]
        Ad = np.zeros((n, n))
        Ad[0, :] = -acoef[1:]
        if n > 1:
            Ad[1:, :-1] = np.eye(n - 1)
        Bd = np.zeros((n, 1))
        Bd[0, 0] = 1.0
        C = (bcoef[1:] - D * acoef[1:]).reshape(1, -1)
        try:
            A = _logm(Ad) / ts
        except (ValueError, np.linalg.LinAlgError) as exc:
            err(f"d2c: لگاریتم ماتریسی شدنی نیست ({exc})")
        if np.max(np.abs(A.imag)) > 1e-8 * (1 + np.max(
                np.abs(A.real))):
            err("d2c: قطب گسسته روی محور حقیقی منفی است و "
                "معادل پیوستهٔ حقیقی با zoh ندارد")
        A = A.real
        aug = np.zeros((2 * n, 2 * n))
        aug[:n, :n] = A * ts
        aug[:n, n:] = np.eye(n) * ts
        phi = _expm(aug)[:n, n:]
        try:
            B = np.linalg.solve(phi, Bd)
        except np.linalg.LinAlgError:
            err("d2c: بازیابی B شدنی نیست (Phi تکین)")
        cnum, cden = _signal.ss2tf(A, B, C, np.array([[D]]))
        return make_struct(np.asarray(cnum, float).ravel(),
                           np.asarray(cden, float).ravel(), 0.0)

    cat = "کنترل و سیستم"
    return {
        "c2d": (c2d,
                "sysd = c2d(sys, Ts)  یا  c2d(sys, Ts, 'tustin')\n"
                "گسسته‌سازی سامانهٔ پیوسته با دورهٔ Ts: روش "
                "'zoh' (پیش‌فرض، نگهدارندهٔ مرتبهٔ صفر، دقیق "
                "برای ورودی پله‌ای)، 'foh'، 'impulse' یا "
                "'tustin' (دوضلعی، پایداری را نگه می‌دارد). "
                "خروجی ساختار tf با Ts>0 است.\n"
                "مثال: sysd = c2d(tf(1, [1 1]), 0.1)",
                (-1, 1), cat),
        "d2c": (d2c,
                "sys = d2c(sysd)  یا  d2c(sysd, 'tustin')\n"
                "وارون c2d: سامانهٔ گسسته (Ts>0) را با همان "
                "روش به پیوسته برمی‌گرداند؛ Ts از خود ساختار "
                "خوانده می‌شود و می‌توان صریح هم داد.\n"
                "مثال: sys = d2c(c2d(tf(1, [1 1]), 0.1))",
                (-1, 1), cat),
    }
