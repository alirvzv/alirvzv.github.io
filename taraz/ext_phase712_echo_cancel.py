"""Phase 712: acoustic echo cancellation (echo_cancel).

Normalised least-mean-squares adaptive FIR: the far-end reference x
is filtered through the adapting estimate of the echo path, the
estimate is subtracted from the microphone signal d, and the residual
drives the NLMS update with step size Mu and a small regulariser so
silence in the reference cannot blow the filter up.  The estimated
echo path and the echo return loss enhancement (ERLE) over the second
half of the signal are reported.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def echo_cancel(it, a):
        if len(a) < 2 or len(a) % 2 != 0:
            raise EvalError("echo_cancel دو ورودی و گزینه‌های جفت "
                            "نام-مقدار می‌خواهد: [y, w, info] = "
                            "echo_cancel(d, x, 'Length', 128, "
                            "'Mu', 0.5)")
        try:
            d = np.asarray(H["as_array"](a[0]), dtype=float).ravel()
            x = np.asarray(H["as_array"](a[1]), dtype=float).ravel()
        except Exception:
            raise EvalError("echo_cancel: d و x باید بردار عددی "
                            "باشند") from None
        if d.size != x.size or d.size < 16 \
                or not np.all(np.isfinite(d)) \
                or not np.all(np.isfinite(x)):
            raise EvalError("echo_cancel: d (میکروفون) و x (مرجع "
                            "دوردست) بردارهای هم‌طول متناهی دست‌کم "
                            "16 نمونه‌ای‌اند")
        if d.size > 2000000:
            raise EvalError("echo_cancel: سیگنال از سقف 2 میلیون "
                            "نمونه بزرگ‌تر است")
        opts = H["name_value"]("echo_cancel", list(a[2:]),
                               ["Length", "Mu", "Leakage"])
        length = int(H["scalar"](opts["Length"])) \
            if "Length" in opts else 128
        if length < 1 or length > 8192:
            raise EvalError("echo_cancel: Length میان 1 و 8192 است")
        mu = float(H["scalar"](opts["Mu"])) if "Mu" in opts else 0.5
        if not np.isfinite(mu) or not 0 < mu < 2:
            raise EvalError("echo_cancel: Mu میان 0 و 2 است")
        leak = float(H["scalar"](opts["Leakage"])) \
            if "Leakage" in opts else 0.0
        if not 0.0 <= leak < 1.0:
            raise EvalError("echo_cancel: Leakage میان 0 و 1 است")

        n = d.size
        w = np.zeros(length)
        y = np.zeros(n)
        buf = np.zeros(length)
        eps = 1e-8
        for i in range(n):
            buf = np.roll(buf, 1)
            buf[0] = x[i]
            est = float(w @ buf)
            err = d[i] - est
            y[i] = err
            norm = float(buf @ buf) + eps
            w = (1.0 - leak) * w + (mu * err / norm) * buf
        half = n // 2
        d_pow = float(np.mean(d[half:] ** 2))
        y_pow = float(np.mean(y[half:] ** 2))
        erle = 10.0 * math.log10(d_pow / y_pow) \
            if d_pow > 0 and y_pow > 0 else float("inf")
        fields = ["erleDb", "micRms", "residualRms", "filterLength"]
        row = {
            "erleDb": num(erle),
            "micRms": num(math.sqrt(float(np.mean(d ** 2)))),
            "residualRms": num(math.sqrt(float(np.mean(y ** 2)))),
            "filterLength": num(length),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [y.reshape(-1, 1), w.reshape(-1, 1),
                              info])

    return {"echo_cancel": (
        echo_cancel,
        "[y, w, info] = echo_cancel(d, x, 'Length', L, 'Mu', mu, "
        "'Leakage', l)\n"
        "حذف پژواک صوتی با فیلتر تطبیقی NLMS: مرجع دوردست x از برآورد "
        "در حال تطبیق مسیر پژواک (FIR به طول L) می‌گذرد و از سیگنال "
        "میکروفون d کم می‌شود؛ مانده y فیلتر را با گام mu به‌روز "
        "می‌کند. w مسیر پژواک برآوردشده و info بهبود تلفات بازگشت "
        "پژواک (ERLE بر حسب dB روی نیمهٔ دوم) را دارد.\n"
        "مثال: n = 4000; x = (mod(sin(12.9898*(1:n))*43758.5453,1)-0.5)'; "
        "d = zeros(n,1); d(3:n) = 0.5*x(1:n-2); "
        "[y, w, info] = echo_cancel(d, x, 'Length', 16)",
        (-1, 3), "بینایی و صوت")}
