"""Phase 302: ellip / ellipord / cheb1ord filter design.

cheby1 already exists (phase 218); the elliptic (Cauer) design
was missing. ellip follows the same output convention as
cheby1/butter2: [b, a], or [z, p, k], or state space
[A, B, C, D] by requested output count. ellipord/cheb1ord are
the order estimators matching buttord (phase 301).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    multi_out = H["multi_out"]

    def err(msg):
        raise EvalError(msg)

    def real(name, v, what):
        if text_of(v) is not None:
            err(f"{name}: {what} عددی است، نه رشته")
        a = as_array(v)
        if not isinstance(a, np.ndarray) or a.ndim != 2:
            err(f"{name}: {what} ماتریس عددی دوبعدی است")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err(f"{name}: {what} باید حقیقی باشد")
            a = a.real
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            err(f"{name}: {what} باید متناهی باشد (NaN و Inf نه)")
        return a

    def scalar(name, v, what):
        a = real(name, v, what)
        if a.size != 1:
            err(f"{name}: {what} اسکالر است")
        return float(a.ravel()[0])

    def edges(name, v, what, analog):
        a = real(name, v, what)
        if a.size not in (1, 2) or min(a.shape) != 1:
            err(f"{name}: {what} اسکالر یا جفت [W1 W2] است")
        w = a.ravel()
        if np.any(w <= 0):
            err(f"{name}: {what} مثبت است")
        if not analog and np.any(w >= 1):
            err(f"{name}: در حالت دیجیتال {what} نرمال‌شده به "
                "نایکوئیست و میان 0 و 1 است")
        if len(w) == 2 and not w[0] < w[1]:
            err(f"{name}: در جفت {what} باید W1 < W2 باشد")
        return w

    def parse_opts(name, opts):
        ftype, analog = None, False
        for opt in opts:
            t = text_of(opt)
            if t is None:
                err(f"{name}: گزینهٔ متنی فقط ftype و 's' است")
            t = t.strip().lower()
            if t == "s" and not analog:
                analog = True
            elif t in ("low", "high", "bandpass", "stop") \
                    and ftype is None:
                ftype = t
            else:
                err(f"{name}: گزینه فقط ftype ('low' و 'high' و "
                    "'bandpass' و 'stop') و 's' برای آنالوگ است")
        return ftype, analog

    def ellip(it, a):
        if len(a) not in (4, 5, 6):
            err("ellip چهار تا شش ورودی می‌خواهد: "
                "[b, a] = ellip(n, Rp, Rs, Wn) یا با ftype "
                "و/یا 's'")
        n_f = scalar("ellip", a[0], "مرتبهٔ n")
        if n_f != int(n_f) or n_f < 1 or n_f > 100:
            err("ellip: مرتبهٔ n عدد صحیح میان 1 و 100 است")
        n = int(n_f)
        rp = scalar("ellip", a[1], "موج گذر Rp")
        rs = scalar("ellip", a[2], "تضعیف توقف Rs")
        if not rp > 0:
            err("ellip: Rp مثبت است (dB)")
        if not rs > rp:
            err("ellip: Rs باید از Rp بزرگ‌تر باشد (dB)")
        ftype, analog = parse_opts("ellip", a[4:])
        wn = edges("ellip", a[3], "فرکانس قطع Wn", analog)
        if ftype is None:
            ftype = "low" if len(wn) == 1 else "bandpass"
        if len(wn) == 1 and ftype in ("bandpass", "stop"):
            err(f"ellip: '{ftype}' جفت Wn=[W1 W2] می‌خواهد")
        if len(wn) == 2 and ftype in ("low", "high"):
            err(f"ellip: '{ftype}' Wn اسکالر می‌خواهد")
        btype = {"low": "lowpass", "high": "highpass",
                 "bandpass": "bandpass", "stop": "bandstop"}[ftype]
        from scipy import signal
        requested = it._nout_stack[-1]
        if requested >= 3:
            z, p, k = signal.ellip(n, rp, rs, wn, btype=btype,
                                   analog=analog, output="zpk")
            if requested == 3:
                return multi_out(it, [
                    np.asarray(z).reshape(-1, 1),
                    np.asarray(p).reshape(-1, 1),
                    np.array([[float(k)]])])
            A, B, C, D = signal.zpk2ss(z, p, k)
            return multi_out(it, [np.asarray(A, float),
                                  np.asarray(B, float),
                                  np.asarray(C, float),
                                  np.asarray(D, float)])
        b, den = signal.ellip(n, rp, rs, wn, btype=btype,
                              analog=analog, output="ba")
        b = np.asarray(b, float).ravel()
        den = np.asarray(den, float).ravel()
        width = max(len(b), len(den))
        b = np.pad(b, (width - len(b), 0))
        den = np.pad(den, (width - len(den), 0))
        return multi_out(it, [b.reshape(1, -1),
                              den.reshape(1, -1)])

    def make_ord(name, scipy_name):
        def fn(it, a):
            if len(a) not in (4, 5):
                err(f"{name} چهار یا پنج ورودی می‌خواهد: "
                    f"[n, Wn] = {name}(Wp, Ws, Rp, Rs) یا با "
                    "'s' برای آنالوگ")
            analog = False
            if len(a) == 5:
                t = text_of(a[4])
                if t is None or t.strip().lower() != "s":
                    err(f"{name}: گزینهٔ پنجم فقط 's' است")
                analog = True
            wp = edges(name, a[0], "لبهٔ گذر Wp", analog)
            ws = edges(name, a[1], "لبهٔ توقف Ws", analog)
            if len(wp) != len(ws):
                err(f"{name}: Wp و Ws هم‌اندازه‌اند")
            rp = scalar(name, a[2], "موج گذر Rp")
            rs = scalar(name, a[3], "تضعیف توقف Rs")
            if not rp > 0:
                err(f"{name}: Rp مثبت است (dB)")
            if not rs > rp:
                err(f"{name}: Rs باید از Rp بزرگ‌تر باشد (dB)")
            if len(wp) == 1 and wp[0] == ws[0]:
                err(f"{name}: Wp و Ws نباید برابر باشند")
            if len(wp) == 2 and not (ws[0] < wp[0]
                                     and wp[1] < ws[1]):
                err(f"{name}: لبه‌های توقف بیرون لبه‌های "
                    "گذرند: Ws(1) < Wp(1) < Wp(2) < Ws(2)")
            from scipy import signal
            make = getattr(signal, scipy_name)
            try:
                n, wn = make(wp if len(wp) == 2 else wp[0],
                             ws if len(ws) == 2 else ws[0],
                             rp, rs, analog=analog)
            except ValueError as exc:
                err(f"{name}: مشخصات شدنی نیست ({exc})")
            wn = np.atleast_1d(np.asarray(wn, float)).ravel()
            return multi_out(it, [np.array([[float(n)]]),
                                  wn.reshape(1, -1)])
        return fn

    cat = "سیگنال و FFT"
    return {
        "ellip": (ellip,
                  "[b, a] = ellip(n, Rp, Rs, Wn)  یا  "
                  "[z, p, k] = ellip(n, Rp, Rs, Wn, 'high')\n"
                  "فیلتر بیضوی (کائر) مرتبهٔ n با موج گذر Rp و "
                  "تضعیف توقف Rs دسی‌بل: تندترین گذر میان "
                  "باترورث و چبیشف به بهای موج در هر دو باند. "
                  "دیجیتال با Wn نرمال‌شده به نایکوئیست، آنالوگ "
                  "با 's'. ftype یکی از 'low' و 'high' و "
                  "'bandpass' و 'stop' و خروجی بر حسب شمار "
                  "[b, a] یا [z, p, k] یا [A, B, C, D] است.\n"
                  "مثال: [b, a] = ellip(4, 1, 40, 0.5)",
                  (-1, 4), cat),
        "ellipord": (make_ord("ellipord", "ellipord"),
                     "[n, Wn] = ellipord(Wp, Ws, Rp, Rs)\n"
                     "کمترین مرتبهٔ فیلتر بیضوی و Wn برای لبه‌های "
                     "گذر و توقف و Rp و Rs داده‌شده؛ خروجی را به "
                     "ellip بده. 's' یعنی آنالوگ.\n"
                     "مثال: [n, Wn] = ellipord(0.4, 0.6, 3, 40)",
                     (-1, 2), cat),
        "cheb1ord": (make_ord("cheb1ord", "cheb1ord"),
                     "[n, Wn] = cheb1ord(Wp, Ws, Rp, Rs)\n"
                     "کمترین مرتبهٔ فیلتر چبیشف نوع یک و Wn برای "
                     "مشخصات داده‌شده؛ خروجی را به cheby1 بده. "
                     "'s' یعنی آنالوگ.\n"
                     "مثال: [n, Wn] = cheb1ord(0.4, 0.6, 3, 40)",
                     (-1, 2), cat),
    }
