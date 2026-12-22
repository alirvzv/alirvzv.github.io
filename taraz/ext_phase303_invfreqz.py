"""Phase 303: invfreqz -- fit a digital filter to a response.

freqz already exists (core, plus freqz2 in phase 218); the
inverse problem was missing. Levy's equation-error least
squares, refined by Sanathanan-Koerner reweighting
(w_k = 1/|A(e^{jw_k})|^2 from the previous iterate), which
turns the equation error into a close approximation of the
true output error |H - B/A|^2.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    multi_out = H["multi_out"]

    def err(msg):
        raise EvalError(msg)

    def vec(name, v, what, complex_ok=False):
        if text_of(v) is not None:
            err(f"{name}: {what} عددی است، نه رشته")
        a = as_array(v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.size == 0 or min(a.shape) != 1:
            err(f"{name}: {what} بردار ناتهی است")
        a = a.ravel()
        if not complex_ok and np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err(f"{name}: {what} باید حقیقی باشد")
            a = a.real
        if not np.all(np.isfinite(a)):
            err(f"{name}: {what} باید متناهی باشد")
        return a

    def order(name, v, what):
        a = vec(name, v, what)
        if a.size != 1:
            err(f"{name}: {what} اسکالر است")
        x = float(a[0])
        if x != int(x) or x < 0 or x > 200:
            err(f"{name}: {what} عدد صحیح میان 0 و 200 است")
        return int(x)

    def invfreqz(it, a):
        if len(a) not in (4, 5):
            err("invfreqz چهار یا پنج ورودی می‌خواهد: "
                "[b, a] = invfreqz(h, w, nb, na) یا با وزن wt")
        h = vec("invfreqz", a[0], "پاسخ مختلط h",
                complex_ok=True).astype(complex)
        w = vec("invfreqz", a[1], "فرکانس w").astype(float)
        if len(h) != len(w):
            err("invfreqz: h و w هم‌طول‌اند "
                f"({len(h)} در برابر {len(w)})")
        if np.any(w < 0) or np.any(w > np.pi):
            err("invfreqz: w میان 0 و pi است (rad/sample)")
        nb = order("invfreqz", a[2], "درجهٔ صورت nb")
        na = order("invfreqz", a[3], "درجهٔ مخرج na")
        if len(w) < nb + na + 1:
            err("invfreqz: نقطه‌های فرکانسی از شمار مجهول‌ها "
                f"کمترند ({len(w)} < {nb + na + 1})")
        wt = np.ones(len(w))
        if len(a) == 5:
            wt = vec("invfreqz", a[4], "وزن wt").astype(float)
            if len(wt) != len(w):
                err("invfreqz: wt هم‌طول h است")
            if np.any(wt < 0) or not np.any(wt > 0):
                err("invfreqz: wt نامنفی و ناصفر در جایی است")
        # Design matrices: E_b[k, j] = e^{-j w_k j}, j = 0..nb;
        # E_a[k, j] = e^{-j w_k j}, j = 1..na.  Equation error:
        # E_b b - h .* (E_a a_tail) = h  (a0 fixed to 1).
        eb = np.exp(-1j * np.outer(w, np.arange(nb + 1)))
        ea = np.exp(-1j * np.outer(w, np.arange(1, na + 1))) \
            if na else np.zeros((len(w), 0), dtype=complex)
        theta = None
        weight = wt.copy()
        for _ in range(50):
            sw = np.sqrt(weight)
            m = np.hstack([eb, -h[:, None] * ea]) * sw[:, None]
            rhs = h * sw
            # Real coefficients: stack real and imaginary parts.
            mr = np.vstack([m.real, m.imag])
            rr = np.concatenate([rhs.real, rhs.imag])
            sol, *_ = np.linalg.lstsq(mr, rr, rcond=None)
            if theta is not None and np.max(
                    np.abs(sol - theta)) < 1e-12 * (
                    1 + np.max(np.abs(sol))):
                theta = sol
                break
            theta = sol
            if na == 0:
                break
            den_resp = 1.0 + ea @ theta[nb + 1:]
            weight = wt / np.maximum(np.abs(den_resp) ** 2,
                                     1e-300)
        b = theta[:nb + 1]
        den = np.concatenate([[1.0], theta[nb + 1:]])
        return multi_out(it, [b.reshape(1, -1),
                              den.reshape(1, -1)])

    cat = "سیگنال و FFT"
    return {
        "invfreqz": (invfreqz,
                     "[b, a] = invfreqz(h, w, nb, na)  یا  "
                     "invfreqz(h, w, nb, na, wt)\n"
                     "برازش فیلتر دیجیتال با صورت درجهٔ nb و مخرج "
                     "درجهٔ na (a(1)=1) به پاسخ مختلط h در "
                     "فرکانس‌های w میان 0 و pi: کمینه‌سازی خطای "
                     "خروجی با وزن wt به روش لوی و بازوزن‌دهی "
                     "ساناتانان-کورنر. وارون freqz است.\n"
                     "مثال: w = linspace(0, pi, 64); "
                     "h = ones(1, 64) ./ (1 - 0.5*exp(-1i*w)); "
                     "[b, a] = invfreqz(h, w, 0, 1)",
                     (-1, 2), cat),
    }
