"""Phase 311: sysbandwidth, dcgain, damp.

margin exists (phase 180); sysbandwidth/dcgain were missing.
sysbandwidth is the -3 dB frequency relative to DC gain, found
by a log scan refined with bisection on the exact response.
damp reports natural frequency and damping ratio per pole.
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
            ts = float(np.asarray(d["Ts"]).ravel()[0]) \
                if "Ts" in s.fields else 0.0
            return (poly(name, d["Numerator"]),
                    poly(name, d["Denominator"]), a[1:], ts)
        if len(a) >= 2:
            return poly(name, a[0]), poly(name, a[1]), a[2:], 0.0
        err(f"{name}: سامانه می‌خواهد: {name}(tf(num, den)) "
            f"یا {name}(num, den)")

    def trailing_zeros(p):
        k = 0
        for v in p[::-1]:
            if v == 0:
                k += 1
            else:
                break
        return k

    def dc_value(num, den):
        """G(0) with integrator/differentiator limits."""
        zn, zd = trailing_zeros(num), trailing_zeros(den)
        if np.all(num == 0):
            return 0.0
        if zd > zn:
            # sign from the first nonzero trailing coefficients
            s = np.sign(num[len(num) - 1 - zn]
                        / den[len(den) - 1 - zd])
            return float(s * np.inf)
        if zn > zd:
            return 0.0
        return float(num[-1] / den[-1])

    def dcgain(it, a):
        num, den, rest, ts = parse_sys("dcgain", a)
        if rest:
            err("dcgain(sys) فقط سامانه می‌خواهد")
        if np.all(den == 0):
            err("dcgain: مخرج صفر است")
        if ts > 0:
            # Discrete DC gain is G(z=1), not G(0);
            # cancel shared (z-1) factors first so an
            # integrator pole at z=1 gives Inf.
            n_, d_ = num.astype(float), den.astype(float)
            while len(d_) > 1 and abs(np.sum(d_)) < 1e-12 \
                    and abs(np.sum(n_)) < 1e-12:
                n_ = np.polydiv(n_, [1.0, -1.0])[0]
                d_ = np.polydiv(d_, [1.0, -1.0])[0]
            if abs(np.sum(d_)) < 1e-12:
                return np.array([[float(
                    np.sign(np.sum(n_)) * np.inf)]])
            return np.array([[float(np.sum(n_)
                                     / np.sum(d_))]])
        return np.array([[dc_value(num, den)]])

    def sysbandwidth(it, a):
        num, den, rest, ts = parse_sys("sysbandwidth", a)
        if rest:
            err("sysbandwidth(sys) فقط سامانه می‌خواهد")
        if np.all(den == 0):
            err("sysbandwidth: مخرج صفر است")
        g0 = dc_value(num, den)
        if g0 == 0 or not np.isfinite(g0):
            err("sysbandwidth: بهرهٔ DC صفر یا بی‌نهایت است و "
                "پهنای باند نسبت به DC تعریف نمی‌شود")
        target = abs(g0) / np.sqrt(2.0)

        def mag(w):
            return abs(np.polyval(num, 1j * w)
                       / np.polyval(den, 1j * w))

        w = np.logspace(-8, 10, 3601)
        s = 1j * w
        mags = np.abs(np.polyval(num, s) / np.polyval(den, s))
        # First downward crossing of the -3 dB level.
        for i in range(len(w) - 1):
            if mags[i] >= target > mags[i + 1]:
                lo, hi = w[i], w[i + 1]
                for _ in range(200):
                    mid = np.sqrt(lo * hi)
                    if mag(mid) >= target:
                        lo = mid
                    else:
                        hi = mid
                    if hi / lo - 1 < 1e-13:
                        break
                return np.array([[float(np.sqrt(lo * hi))]])
        return np.array([[np.inf]])

    def damp(it, a):
        if len(a) != 1:
            err("damp یک ورودی می‌خواهد: [wn, zeta, p] = "
                "damp(sys) یا damp(p) یا damp(A)")
        v = a[0]
        if isinstance(v, StructArray):
            num, den, _rest, _ts = parse_sys("damp", a)
            if len(den) < 2:
                err("damp: سامانه قطب ندارد")
            poles = np.roots(den)
        else:
            arr = H["as_array"](v)
            if isinstance(arr, str) or arr.ndim != 2 \
                    or arr.size == 0:
                err("damp: ورودی سامانه یا بردار قطب یا ماتریس "
                    "A است")
            if not np.all(np.isfinite(arr)):
                err("damp: ورودی متناهی است")
            if min(arr.shape) == 1:
                poles = arr.ravel().astype(complex)
            elif arr.shape[0] == arr.shape[1]:
                poles = np.linalg.eigvals(arr.astype(complex))
            else:
                err("damp: ماتریس A مربعی است")
        wn = np.abs(poles)
        zeta = np.where(wn > 0, -poles.real / np.maximum(wn,
                                                         1e-300),
                        1.0)
        order = np.argsort(wn)
        poles, wn, zeta = poles[order], wn[order], zeta[order]
        return H["multi_out"](it, [wn.reshape(-1, 1),
                                   zeta.reshape(-1, 1),
                                   poles.reshape(-1, 1)])

    cat = "کنترل و سیستم"
    return {
        "sysbandwidth": (sysbandwidth,
                      "wb = sysbandwidth(sys)\n"
                      "پهنای باند: نخستین فرکانسی (rad/s) که "
                      "بزرگی پاسخ به ‎-3dB‎ زیر بهرهٔ DC می‌رسد، "
                      "با پویش لگاریتمی و پالایش دوبخشی روی پاسخ "
                      "دقیق. اگر هرگز نرسد Inf است. (نام bandwidth برای "
                      "پهنای باند ماتریس گراف گرفته شده است.)\n"
                      "مثال: wb = sysbandwidth(tf(1, [1 1]))",
                      (-1, 1), cat),
        "dcgain": (dcgain,
                   "k = dcgain(sys)\n"
                   "بهرهٔ DC یعنی G(0) و برای سامانهٔ گسسته G(z=1): برای انتگرال‌گیر Inf و "
                   "برای مشتق‌گیر صفر و در غیر این صورت نسبت "
                   "ضریب‌های ثابت صورت و مخرج.\n"
                   "مثال: k = dcgain(tf(2, [1 1]))",
                   (-1, 1), cat),
        "damp": (damp,
                 "[wn, zeta, p] = damp(sys)  یا  damp(p)  یا  "
                 "damp(A)\n"
                 "فرکانس طبیعی wn=|p| و نسبت میرایی "
                 "zeta=-Re(p)/|p| هر قطب، مرتب‌شده بر حسب wn. "
                 "قطب حقیقی پایدار zeta=1 و ناپایدار zeta=-1 "
                 "دارد.\n"
                 "مثال: [wn, zeta, p] = damp(tf(1, [1 1 1]))",
                 (-1, 3), cat),
    }
