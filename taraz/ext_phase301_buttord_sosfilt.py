"""Phase 301: buttord (Butterworth order) and sosfilt.

butter itself is in the core, so this phase adds the missing
order-estimation step (pass/stop edges + ripple/attenuation ->
minimum order and cutoff, via the bilinear-warped analog
prototype, scipy.signal.buttord) and second-order-section
filtering, the numerically safe way to run high-order IIR
filters designed as [z, p, k] / sos.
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

    def edges(name, v, what, analog):
        a = real(name, v, what)
        if a.size not in (1, 2) or min(a.shape) != 1:
            err(f"{name}: {what} اسکالر یا جفت [W1 W2] است")
        w = a.ravel()
        if np.any(w <= 0):
            err(f"{name}: {what} مثبت است")
        if not analog and np.any(w >= 1):
            err(f"{name}: در حالت دیجیتال {what} نرمال‌شده به "
                "فرکانس نایکوئیست و میان 0 و 1 است")
        if len(w) == 2 and not w[0] < w[1]:
            err(f"{name}: در جفت {what} باید W1 < W2 باشد")
        return w

    def buttord(it, a):
        if len(a) not in (4, 5):
            err("buttord چهار یا پنج ورودی می‌خواهد: "
                "[n, Wn] = buttord(Wp, Ws, Rp, Rs) یا با 's' "
                "برای آنالوگ")
        analog = False
        if len(a) == 5:
            t = text_of(a[4])
            if t is None or t.strip().lower() != "s":
                err("buttord: گزینهٔ پنجم فقط 's' (آنالوگ) است")
            analog = True
        wp = edges("buttord", a[0], "لبهٔ گذر Wp", analog)
        ws = edges("buttord", a[1], "لبهٔ توقف Ws", analog)
        if len(wp) != len(ws):
            err("buttord: Wp و Ws هم‌اندازه‌اند (هر دو اسکالر "
                "یا هر دو جفت)")
        rp_a = real("buttord", a[2], "موج گذر Rp")
        rs_a = real("buttord", a[3], "تضعیف توقف Rs")
        if rp_a.size != 1 or rs_a.size != 1:
            err("buttord: Rp و Rs اسکالرند (dB)")
        rp, rs = float(rp_a.ravel()[0]), float(rs_a.ravel()[0])
        if not rp > 0:
            err("buttord: Rp مثبت است (dB)")
        if not rs > rp:
            err("buttord: Rs باید از Rp بزرگ‌تر باشد (dB)")
        # The stop edge must lie outside the pass edge(s).
        if len(wp) == 1:
            if wp[0] == ws[0]:
                err("buttord: Wp و Ws نباید برابر باشند")
        elif not (ws[0] < wp[0] and wp[1] < ws[1]):
            err("buttord: در حالت میان‌گذر لبه‌های توقف بیرون "
                "لبه‌های گذرند: Ws(1) < Wp(1) < Wp(2) < Ws(2)")
        from scipy import signal
        try:
            n, wn = signal.buttord(
                wp if len(wp) == 2 else wp[0],
                ws if len(ws) == 2 else ws[0],
                rp, rs, analog=analog)
        except ValueError as exc:
            err(f"buttord: مشخصات شدنی نیست ({exc})")
        wn = np.atleast_1d(np.asarray(wn, dtype=float)).ravel()
        return multi_out(it, [np.array([[float(n)]]),
                              wn.reshape(1, -1)])

    def sosfilt(it, a):
        if len(a) not in (2, 3):
            err("sosfilt دو یا سه ورودی می‌خواهد: "
                "y = sosfilt(sos, x) یا sosfilt(sos, x, dim)")
        sos = real("sosfilt", a[0], "ماتریس بخش‌ها sos")
        if sos.shape[1] != 6 or sos.shape[0] < 1:
            err("sosfilt: sos ماتریس Lx6 است؛ هر سطر "
                "[b0 b1 b2 a0 a1 a2] یک بخش درجهٔ دو")
        if np.any(sos[:, 3] == 0):
            err("sosfilt: a0 هر بخش ناصفر است")
        x = as_array(a[1]) if text_of(a[1]) is None else None
        if not isinstance(x, np.ndarray) or x.ndim != 2 \
                or x.size == 0:
            err("sosfilt: x بردار یا ماتریس عددی ناتهی است")
        if not np.all(np.isfinite(x)):
            err("sosfilt: x باید متناهی باشد")
        dim = None
        if len(a) == 3:
            d = real("sosfilt", a[2], "dim")
            if d.size != 1 or float(d.ravel()[0]) not in (1.0, 2.0):
                err("sosfilt: dim یک یا دو است")
            dim = int(d.ravel()[0]) - 1
        # MATLAB filters along the first non-singleton dimension.
        axis = dim if dim is not None else (0 if x.shape[0] > 1
                                            else 1)
        from scipy import signal
        y = signal.sosfilt(sos, x.astype(complex)
                           if np.iscomplexobj(x) else x.astype(float),
                           axis=axis)
        return np.asarray(y)

    cat = "سیگنال و FFT"
    return {
        "buttord": (buttord,
                    "[n, Wn] = buttord(Wp, Ws, Rp, Rs)  یا  "
                    "buttord(Wp, Ws, Rp, Rs, 's')\n"
                    "کمترین مرتبهٔ فیلتر باترورث و فرکانس قطع Wn "
                    "برای لبهٔ گذر Wp و لبهٔ توقف Ws با موج گذر "
                    "حداکثر Rp و تضعیف توقف دست‌کم Rs دسی‌بل. "
                    "دیجیتال: لبه‌ها نرمال‌شده به نایکوئیست؛ "
                    "آنالوگ با 's' بر حسب rad/s. جفت لبه یعنی "
                    "میان‌گذر/میان‌توقف و مرتبهٔ برگشتی مرتبهٔ "
                    "نمونهٔ اولیه است. خروجی را به butter بده.\n"
                    "مثال: [n, Wn] = buttord(0.4, 0.6, 3, 40)",
                    (-1, 2), cat),
        "sosfilt": (sosfilt,
                    "y = sosfilt(sos, x)  یا  sosfilt(sos, x, dim)\n"
                    "پالایش IIR به‌صورت بخش‌های درجهٔ دو: sos "
                    "ماتریس Lx6 با سطرهای [b0 b1 b2 a0 a1 a2]. "
                    "برای فیلترهای مرتبه‌بالا از ضرایب مستقیم "
                    "[b, a] پایدارتر است. پالایش در راستای dim "
                    "(پیش‌فرض: نخستین بعد غیرتک‌عضوی) و شرط "
                    "آغازین صفر.\n"
                    "مثال: y = sosfilt([1 0 0 1 -0.5 0], "
                    "[1 0 0 0])",
                    (-1, 1), cat),
    }
