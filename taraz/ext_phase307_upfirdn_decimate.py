"""Phase 307: upfirdn and decimate (multirate basics).

conv2/xcorr exist (phase 220); changing the sample rate was
missing. upfirdn upsamples by p, filters with h and
downsamples by q in one polyphase step (scipy.signal.upfirdn);
decimate anti-alias filters (FIR, linear phase, delay
compensated) before dropping samples.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]

    def err(msg):
        raise EvalError(msg)

    def vec(name, v, what):
        if text_of(v) is not None:
            err(f"{name}: {what} عددی است، نه رشته")
        a = as_array(v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.size == 0 or min(a.shape) != 1:
            err(f"{name}: {what} بردار ناتهی است")
        if not np.all(np.isfinite(a)):
            err(f"{name}: {what} باید متناهی باشد")
        return a

    def pos_int(name, v, what, hi=10000):
        a = vec(name, v, what)
        if a.size != 1:
            err(f"{name}: {what} اسکالر است")
        x = float(np.real(a.ravel()[0]))
        if x != int(x) or x < 1 or x > hi:
            err(f"{name}: {what} عدد صحیح میان 1 و {hi} است")
        return int(x)

    def upfirdn(it, a):
        if not 2 <= len(a) <= 4:
            err("upfirdn دو تا چهار ورودی می‌خواهد: "
                "y = upfirdn(x, h, p, q)")
        xa = vec("upfirdn", a[0], "x")
        row = xa.shape[0] == 1 and xa.shape[1] > 1
        x = xa.ravel()
        h = vec("upfirdn", a[1], "فیلتر h").ravel()
        p = pos_int("upfirdn", a[2], "ضریب افزایش p") \
            if len(a) >= 3 else 1
        q = pos_int("upfirdn", a[3], "ضریب کاهش q") \
            if len(a) == 4 else 1
        from scipy import signal
        y = signal.upfirdn(h, x, up=p, down=q)
        y = np.asarray(y)
        return y.reshape(1, -1) if row else y.reshape(-1, 1)

    def decimate(it, a):
        if len(a) not in (2, 3):
            err("decimate دو یا سه ورودی می‌خواهد: "
                "y = decimate(x, r) یا decimate(x, r, 'iir')")
        xa = vec("decimate", a[0], "x")
        row = xa.shape[0] == 1 and xa.shape[1] > 1
        x = xa.ravel()
        if np.iscomplexobj(x) and np.any(x.imag != 0):
            err("decimate: x باید حقیقی باشد")
        x = np.real(x).astype(float)
        r = pos_int("decimate", a[1], "ضریب کاهش r", hi=1000)
        ftype = "fir"
        if len(a) == 3:
            t = text_of(a[2])
            if t is None or t.strip().lower() not in ("fir",
                                                      "iir"):
                err("decimate: گزینه فقط 'fir' یا 'iir' است")
            ftype = t.strip().lower()
        if len(x) < 8 * r:
            err("decimate: سیگنال برای این ضریب کوتاه است "
                f"(دست‌کم {8 * r} نمونه)")
        from scipy import signal
        try:
            y = signal.decimate(x, r, ftype=ftype,
                                zero_phase=(ftype == "fir"))
        except ValueError as exc:
            err(f"decimate: شدنی نیست ({exc})")
        y = np.asarray(y, dtype=float)
        return y.reshape(1, -1) if row else y.reshape(-1, 1)

    cat = "سیگنال و FFT"
    return {
        "upfirdn": (upfirdn,
                    "y = upfirdn(x, h, p, q)\n"
                    "چندنرخی: x نخست p برابر بالانمونه، با h "
                    "پالایش و سپس q برابر پایین‌نمونه می‌شود؛ "
                    "طول خروجی ceil(((len(x)-1)*p+len(h))/q) "
                    "است. p و q پیش‌فرض یک‌اند. برای تغییر نرخ "
                    "گویا p/q با فیلتر درون‌یاب به کار می‌رود.\n"
                    "مثال: y = upfirdn([1 2], [1 1], 2, 1)",
                    (-1, 1), cat),
        "decimate": (decimate,
                     "y = decimate(x, r)  یا  decimate(x, r, "
                     "'iir')\n"
                     "کاهش نرخ نمونه‌برداری r برابر با فیلتر "
                     "ضد هم‌پوشانی پیش از حذف نمونه‌ها: 'fir' "
                     "(پیش‌فرض) فاز خطی و تأخیر جبران‌شده، "
                     "'iir' چبیشف مرتبهٔ هشت. طول خروجی "
                     "ceil(len(x)/r).\n"
                     "مثال: t = 0:255; y = decimate("
                     "sin(2*pi*t/64), 4)",
                     (-1, 1), cat),
    }
