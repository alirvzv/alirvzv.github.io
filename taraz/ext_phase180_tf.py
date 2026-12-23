"""Phase 180: tf, bode, nyquist, margin.

tf(num, den) builds the system struct the control phases share
(Numerator/Denominator/Ts). Frequency response is evaluated
directly as num(jw)/den(jw); margin finds gain/phase crossovers
by a dense log scan refined with bisection on the exact
response, so reported margins are not grid artefacts.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def poly(name, v):
        arr = H["as_array"](v)
        if isinstance(arr, str) or arr.ndim != 2 \
                or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(f"{name}: بردار ضرایب چندجمله‌ای است")
        if np.iscomplexobj(arr) or not np.all(np.isfinite(arr)):
            raise EvalError(f"{name}: ضرایب حقیقی و متناهی‌اند")
        p = arr.ravel().astype(float)
        nz = np.nonzero(p)[0]
        return p[nz[0]:] if len(nz) else np.array([0.0])

    def parse_sys(name, a):
        if a and isinstance(a[0], StructArray):
            s = a[0]
            if s.size != 1 or "Numerator" not in s.fields \
                    or "Denominator" not in s.fields:
                raise EvalError(
                    f"{name}: سامانه ساختار tf است: "
                    "sys = tf(num, den)")
            d = s.data[0][0]
            return (poly(name, d["Numerator"]),
                    poly(name, d["Denominator"]), a[1:])
        if len(a) >= 2:
            return poly(name, a[0]), poly(name, a[1]), a[2:]
        raise EvalError(
            f"{name}: سامانه می‌خواهد: {name}(tf(num, den)) "
            f"یا {name}(num, den)")

    def response(num, den, w):
        s = 1j * np.asarray(w, dtype=float)
        return np.polyval(num, s) / np.polyval(den, s)

    def freq_vector(name, rest):
        if not rest:
            return np.logspace(-3, 3, 601)
        if len(rest) > 1:
            raise EvalError(f"{name}(sys) یا {name}(sys, w)")
        arr = H["as_array"](rest[0])
        if isinstance(arr, str) or arr.ndim != 2 \
                or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(f"{name}: w بردار فرکانس (rad/s) است")
        w = arr.ravel().astype(float)
        if not np.all(np.isfinite(w)) or np.any(w < 0):
            raise EvalError(
                f"{name}: فرکانس‌ها نامنفی و متناهی‌اند")
        return w

    def tf(it, a):
        if len(a) == 1 and isinstance(a[0], StructArray):
            # tf(sys): conversion from ss/zpk/pid (Plan-2
            # step 83); those structs carry the same
            # Numerator/Denominator/Ts fields.
            s = a[0]
            if s.size != 1 or "Numerator" not in s.fields \
                    or "Denominator" not in s.fields:
                raise EvalError(
                    "tf: سامانهٔ SISO می‌خواهد: ساختار "
                    "ss یا zpk یا pid")
            d = s.data[0][0]
            num = poly("tf", d["Numerator"])
            den = poly("tf", d["Denominator"])
            ts = float(d["Ts"].ravel()[0]) \
                if "Ts" in s.fields else 0.0
            return StructArray(
                ["Numerator", "Denominator", "Ts"],
                [[{"Numerator": num.reshape(1, -1),
                   "Denominator": den.reshape(1, -1),
                   "Ts": np.array([[ts]])}]])
        if len(a) not in (2, 3):
            raise EvalError(
                "tf دو یا سه ورودی می‌خواهد: "
                "sys = tf(num, den) یا tf(num, den, Ts)"
                " یا tf(sys)")
        num = poly("tf", a[0])
        den = poly("tf", a[1])
        if np.all(den == 0):
            raise EvalError("tf: مخرج صفر است")
        if len(num) > len(den):
            raise EvalError(
                "tf: سامانه ناسره است (درجهٔ صورت از مخرج "
                "بیشتر)")
        ts = 0.0
        if len(a) == 3:
            ts = float(H["scalar"](a[2]))
            if ts < 0:
                raise EvalError(
                    "tf: Ts نامنفی است (0 یعنی پیوسته)")
        return StructArray(
            ["Numerator", "Denominator", "Ts"],
            [[{"Numerator": num.reshape(1, -1),
               "Denominator": den.reshape(1, -1),
               "Ts": np.array([[ts]])}]])

    def bode(it, a):
        num, den, rest = parse_sys("bode", a)
        w = freq_vector("bode", rest)
        g = response(num, den, w)
        mag = np.abs(g)
        phase = np.degrees(np.unwrap(np.angle(g)))
        return H["multi_out"](
            it, [mag.reshape(-1, 1), phase.reshape(-1, 1),
                 w.reshape(-1, 1)])

    def nyquist(it, a):
        num, den, rest = parse_sys("nyquist", a)
        w = freq_vector("nyquist", rest)
        g = response(num, den, w)
        return H["multi_out"](
            it, [g.real.reshape(-1, 1), g.imag.reshape(-1, 1),
                 w.reshape(-1, 1)])

    def bisect(f, lo, hi, tol=1e-12):
        flo, fhi = f(lo), f(hi)
        if flo == 0:
            return lo
        for _ in range(200):
            mid = np.sqrt(lo * hi)  # log-scale bisection
            fm = f(mid)
            if abs(fm) < tol or hi / lo - 1 < 1e-12:
                return mid
            if np.sign(fm) == np.sign(flo):
                lo, flo = mid, fm
            else:
                hi, fhi = mid, fm
        return np.sqrt(lo * hi)

    def margin(it, a):
        num, den, rest = parse_sys("margin", a)
        if rest:
            raise EvalError("margin(sys) فقط سامانه می‌خواهد")
        w = np.logspace(-6, 8, 4001)
        g = response(num, den, w)
        mag = np.abs(g)
        phase = np.degrees(np.unwrap(np.angle(g)))
        inf = np.array([[np.inf]])

        def phase_at(freq):
            # Continuous phase anchored to the scan: unwrap from
            # a low reference by integrating sign of steps is
            # fragile; use principal phase shifted near scan.
            val = np.degrees(np.angle(response(num, den, [freq])[0]))
            ref = np.interp(np.log10(freq), np.log10(w), phase)
            while val - ref > 180:
                val -= 360
            while val - ref < -180:
                val += 360
            return val

        # Gain crossover: |G| = 1 -> phase margin (smallest |Pm|).
        pm, wcp = np.inf, np.inf
        logmag = np.log10(mag)
        for i in range(len(w) - 1):
            if logmag[i] == 0 or logmag[i] * logmag[i + 1] < 0:
                wc = bisect(
                    lambda f: np.log10(abs(
                        response(num, den, [f])[0])),
                    w[i], w[i + 1])
                cand = 180 + phase_at(wc)
                if abs(cand) < abs(pm):
                    pm, wcp = cand, wc
        # Phase crossover: phase = -180 (mod 360) -> gain margin.
        gm, wcg = np.inf, np.inf
        for target in (-180.0, -540.0, 180.0):
            shifted = phase - target
            for i in range(len(w) - 1):
                if shifted[i] * shifted[i + 1] < 0:
                    wc = bisect(
                        lambda f, t=target: phase_at(f) - t,
                        w[i], w[i + 1])
                    cand = 1.0 / abs(response(num, den, [wc])[0])
                    if cand < gm:
                        gm, wcg = cand, wc
        return H["multi_out"](it, [
            np.array([[gm]]), np.array([[pm]]),
            np.array([[wcg]]), np.array([[wcp]])])

    cat = "سامانهٔ خطی و کنترل"
    return {
        "tf": (tf,
               "sys = tf(num, den)  یا  tf(num, den, Ts)\n"
               "تابع تبدیل SISO می‌سازد: صورت و مخرج بردار ضرایب از درجهٔ بالا به پایین و Ts دورهٔ نمونه‌برداری (0 یعنی پیوسته). سامانهٔ ناسره خطاست.\n"
               "مثال: sys = tf(1, [1 2 1])",
               (-1, 1), cat),
        "bode": (bode,
                 "[mag, phase, w] = bode(sys)  یا  bode(sys, w)\n"
                 "پاسخ فرکانسی بود: بزرگی (خطی، نه dB) و فاز (درجه، پیوسته‌شده) در فرکانس‌های w رادیان بر ثانیه؛ بی‌ w شبکهٔ لگاریتمی 1e-3 تا 1e3.\n"
                 "مثال: [mag, phase, w] = bode(tf(1, [1 1]), [0.1 1 10])",
                 (-1, 3), cat),
        "nyquist": (nyquist,
                    "[re, im, w] = nyquist(sys)  یا  nyquist(sys, w)\n"
                    "نقاط منحنی نایکوئیست: بخش حقیقی و موهومی G(jw) در فرکانس‌های w.\n"
                    "مثال: [re, im, w] = nyquist(tf(1, [1 1]), [0 1])",
                    (-1, 3), cat),
        "margin": (margin,
                   "[Gm, Pm, Wcg, Wcp] = margin(sys)\n"
                   "حاشیهٔ بهره (نسبت خطی) و حاشیهٔ فاز (درجه) و فرکانس‌های گذرشان را با پویش لگاریتمی و پالایش دوبخشی روی پاسخ دقیق می‌یابد؛ گذر نایافته Inf است.\n"
                   "مثال: [Gm, Pm, Wcg, Wcp] = margin(tf(1, [1 1]))",
                   (-1, 4), cat),
    }
