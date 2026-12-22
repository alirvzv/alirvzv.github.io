"""Phase 744: fractionalft (fractional Fourier transform).

Order alpha (period 4): alpha = 0 identity, 1 the unitary Fourier
transform, 2 reversal, 3 its inverse; intermediate orders rotate
the time-frequency plane by alpha*pi/2.  Samples sit on the
self-dual dimensionless grid t_j = (j - (N-1)/2) * dx with
dx = sqrt(2 pi / N), and the transform is the exact kernel
sqrt((1 - i cot phi)/(2 pi)) exp(i/2 cot phi (t^2+u^2)
- i csc phi t u), phi = alpha pi/2, integrated by quadrature on
that grid (spectrally accurate for smooth signals).  Near integer
orders the exact integer operation is used instead.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    text_of = H["text_of"]

    def num(v):
        return np.array([[float(v)]])

    def fractionalft(it, a):
        if len(a) != 2:
            raise EvalError("fractionalft دو ورودی می‌خواهد: "
                            "[y, u, info] = fractionalft(x, alpha)")
        if text_of(a[0]) is not None:
            raise EvalError("fractionalft: x بردار عددی است، نه رشته")
        x = H["as_array"](a[0])
        if not isinstance(x, np.ndarray) or x.ndim != 2 or min(x.shape) != 1 \
                or x.size < 4:
            raise EvalError("fractionalft: x بردار سیگنال با دست‌کم 4 نمونه است")
        row_input = x.shape[0] == 1
        x = x.astype(complex).ravel()
        if not np.all(np.isfinite(x)):
            raise EvalError("fractionalft: x باید متناهی باشد")
        n = len(x)
        if n > 4096:
            raise EvalError("fractionalft: طول سیگنال بیش از 4096 پشتیبانی نمی‌شود")
        alpha = float(H["scalar"](a[1]))
        if not np.isfinite(alpha):
            raise EvalError("fractionalft: alpha باید متناهی باشد")
        dx = np.sqrt(2 * np.pi / n)
        t = (np.arange(n) - (n - 1) / 2) * dx
        a4 = alpha % 4.0
        nearest = int(round(a4)) % 4
        if abs(a4 - round(a4)) < 1e-10 or abs(a4 - 4.0) < 1e-10:
            if nearest == 0:
                y = x.copy()
            elif nearest == 1:
                # Exact kernel exp(-i u t)/sqrt(N) on the centred
                # grid, via FFT with the half-sample phase factors.
                c = (n - 1) / 2
                j = np.arange(n)
                y = (np.exp(2j * np.pi * c * j / n
                            - 2j * np.pi * c * c / n)
                     * np.fft.fft(x * np.exp(2j * np.pi * c * j / n))
                     / np.sqrt(n))
            elif nearest == 2:
                y = x[::-1].copy()
            else:
                c = (n - 1) / 2
                j = np.arange(n)
                y = (np.exp(-2j * np.pi * c * j / n
                            + 2j * np.pi * c * c / n)
                     * np.fft.ifft(x * np.exp(-2j * np.pi * c * j / n))
                     * np.sqrt(n))
        else:
            phi = a4 * np.pi / 2
            cot = 1.0 / np.tan(phi)
            csc = 1.0 / np.sin(phi)
            C = np.sqrt((1 - 1j * cot) / (2 * np.pi))
            kernel = C * dx * np.exp(
                0.5j * cot * (t[:, None] ** 2 + t[None, :] ** 2)
                - 1j * csc * np.outer(t, t))
            y = kernel @ x
        energy_ratio = float(np.sum(np.abs(y) ** 2)
                             / max(np.sum(np.abs(x) ** 2), 1e-300))
        fields = ["dx", "alpha", "energyRatio"]
        row = {"dx": num(dx), "alpha": num(alpha),
               "energyRatio": num(energy_ratio)}
        out_y = y.reshape(1, -1) if row_input else y.reshape(-1, 1)
        out_u = t.reshape(1, -1) if row_input else t.reshape(-1, 1)
        return multi_out(it, [out_y, out_u, StructArray(fields, [[row]])])

    return {"fractionalft": (
        fractionalft,
        "[y, u, info] = fractionalft(x, alpha)\n"
        "تبدیل فوریهٔ کسری مرتبهٔ alpha با دورهٔ 4: صفر همانی، یک تبدیل "
        "فوریهٔ واحد، دو وارونگی و مرتبه‌های میانی چرخش صفحهٔ زمان-بسامد "
        "به اندازهٔ alpha*pi/2 است. نمونه‌ها روی شبکهٔ بی‌بُعد خوددوگان با "
        "گام sqrt(2*pi/N) نشسته‌اند و هستهٔ دقیق تبدیل با انتگرال‌گیری "
        "روی همان شبکه اعمال می‌شود؛ نزدیک مرتبه‌های صحیح، عمل دقیق "
        "صحیح به کار می‌رود. u شبکهٔ خروجی است.\n"
        "مثال: n = 128; t = ((0:n-1) - (n-1)/2) * sqrt(2*pi/n); "
        "x = exp(-t.^2/2); [y, u, info] = fractionalft(x, 0.5)",
        (-1, 3), "پردازش سیگنال و تصویر")}
