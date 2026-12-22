"""Phase 741: vmd (variational mode decomposition).

Dragomiretskiy-Zosso ADMM in the frequency domain: each mode is a
Wiener filter around its centre frequency omega_k,
u_k = (f - sum_{i!=k} u_i + lambda/2) / (1 + alpha (w - omega_k)^2)
on positive frequencies, centres move to the spectral centroid of
their mode.  tau = 0 (the noise-slack setting) keeps the dual
variable frozen, so broadband noise is not forced into the modes.
Modes are rows, sorted by centre frequency.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    text_of = H["text_of"]

    def num(v):
        return np.array([[float(v)]])

    def vmd(it, a):
        if len(a) not in (2, 3, 4):
            raise EvalError("vmd دو تا چهار ورودی می‌خواهد: "
                            "[modes, centerFreqs, info] = vmd(x, K, alpha, fs)")
        if text_of(a[0]) is not None:
            raise EvalError("vmd: x بردار عددی است، نه رشته")
        x = H["as_array"](a[0])
        if not isinstance(x, np.ndarray) or x.ndim != 2 or min(x.shape) != 1 \
                or x.size < 16:
            raise EvalError("vmd: x بردار سیگنال با دست‌کم 16 نمونه است")
        if np.iscomplexobj(x) and np.any(x.imag != 0):
            raise EvalError("vmd: x باید حقیقی باشد")
        x = np.real(x).astype(float).ravel()
        if not np.all(np.isfinite(x)):
            raise EvalError("vmd: x باید متناهی باشد")
        if len(x) > 200000:
            raise EvalError("vmd: طول سیگنال بیش از 200000 پشتیبانی نمی‌شود")
        kv = H["scalar"](a[1])
        if kv != int(kv) or kv < 1 or kv > 20:
            raise EvalError("vmd: K عدد صحیح میان 1 و 20 است")
        K = int(kv)
        alpha = 2000.0
        if len(a) >= 3:
            alpha = float(H["scalar"](a[2]))
            if alpha <= 0:
                raise EvalError("vmd: alpha باید مثبت باشد")
        fs = 1.0
        if len(a) == 4:
            fs = float(H["scalar"](a[3]))
            if fs <= 0:
                raise EvalError("vmd: fs باید مثبت باشد")
        n = len(x)
        f = np.fft.fftshift(np.fft.fft(x))
        freqs = np.fft.fftshift(np.fft.fftfreq(n))
        pos = freqs >= 0
        u_hat = np.zeros((K, n), dtype=complex)
        omega = np.linspace(0.05, 0.45, K) if K > 1 else np.array([0.1])
        iters = 0
        for iters in range(1, 501):
            old = u_hat.copy()
            total = u_hat.sum(axis=0)
            for k in range(K):
                resid = f - (total - u_hat[k])
                new = resid / (1.0 + alpha * (freqs - omega[k]) ** 2)
                new[~pos] = 0.0
                total = total - u_hat[k] + new
                u_hat[k] = new
                p = np.abs(u_hat[k][pos]) ** 2
                if p.sum() > 0:
                    omega[k] = float(freqs[pos] @ p / p.sum())
            denom = max(np.linalg.norm(old), 1e-300)
            if np.linalg.norm(u_hat - old) / denom < 1e-7:
                break
        order = np.argsort(omega)
        omega = omega[order]
        modes = np.array([
            np.real(np.fft.ifft(np.fft.ifftshift(2.0 * u_hat[k])))
            for k in order])
        bandwidths = np.zeros(K)
        for i, k in enumerate(order):
            p = np.abs(u_hat[k][pos]) ** 2
            if p.sum() > 0:
                bandwidths[i] = float(np.sqrt(
                    ((freqs[pos] - omega[i]) ** 2) @ p / p.sum()) * fs)
        rel = float(np.linalg.norm(x - modes.sum(axis=0))
                    / max(np.linalg.norm(x), 1e-300))
        fields = ["relResidual", "iterations", "bandwidths", "alpha"]
        row = {
            "relResidual": num(rel),
            "iterations": num(iters),
            "bandwidths": bandwidths.reshape(1, -1),
            "alpha": num(alpha),
        }
        return multi_out(it, [modes, (omega * fs).reshape(1, -1),
                              StructArray(fields, [[row]])])

    return {"vmd": (
        vmd,
        "[modes, centerFreqs, info] = vmd(x, K, alpha, fs)\n"
        "تجزیهٔ مد وردشی: K مد باندباریک پیرامون بسامدهای مرکزی با "
        "ADMM در حوزهٔ بسامد (دراگومیرتسکی) جدا می‌شوند؛ هر مد فیلتر "
        "وینری پیرامون مرکزش است و مرکز به مرکزوار طیفی مد می‌رود. "
        "alpha پهنای باند را مهار می‌کند (بزرگ‌تر، باریک‌تر) و "
        "centerFreqs برحسب هرتز با fs داده می‌شود. سطرهای modes "
        "به ترتیب بسامد مرکزی‌اند.\n"
        "مثال: t = (0:511)/512; x = cos(2*pi*10*t) + 0.5*cos(2*pi*60*t); "
        "[modes, centerFreqs, info] = vmd(x, 2, 2000, 512)",
        (-1, 3), "پردازش سیگنال و تصویر")}
