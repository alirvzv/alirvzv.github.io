"""Phase 703: dense optical flow (opticalflow).

Lucas-Kanade on every pixel: image gradients from central differences,
the 2x2 structure tensor summed over a square window (via integral
images, so the cost is independent of window size), and the normal
equations solved with a small Tikhonov term.  The smaller eigenvalue
of the structure tensor is returned as a confidence map: where it is
near zero the aperture problem makes the flow unobservable and the
regularised solution shrinks to zero instead of exploding.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def img(v, what):
        try:
            m = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"opticalflow: {what} باید ماتریس عددی "
                            "باشد") from None
        if m.ndim != 2 or min(m.shape) < 3 \
                or not np.all(np.isfinite(m)):
            raise EvalError(f"opticalflow: {what} باید تصویر عددی "
                            "متناهی دست‌کم 3×3 باشد")
        return m

    def box_sum(m, w):
        # Sum over (2w+1)^2 windows, edge-replicated, via cumsum.
        p = np.pad(m, w, mode="edge")
        c = np.zeros((p.shape[0] + 1, p.shape[1] + 1))
        c[1:, 1:] = np.cumsum(np.cumsum(p, axis=0), axis=1)
        s = 2 * w + 1
        return (c[s:, s:] - c[:-s, s:] - c[s:, :-s] + c[:-s, :-s])

    def opticalflow(it, a):
        if len(a) < 2 or len(a) % 2 != 0:
            raise EvalError("opticalflow دو ورودی و گزینه‌های جفت "
                            "نام-مقدار می‌خواهد: [u, v, info] = "
                            "opticalflow(I1, I2, 'Window', 2)")
        I1 = img(a[0], "I1")
        I2 = img(a[1], "I2")
        if I1.shape != I2.shape:
            raise EvalError("opticalflow: I1 و I2 باید هم‌اندازه باشند")
        if I1.size > 4000000:
            raise EvalError("opticalflow: تصویر از سقف 4 میلیون پیکسل "
                            "بزرگ‌تر است")
        opts = H["name_value"]("opticalflow", list(a[2:]),
                               ["Window", "Lambda"])
        w = int(H["scalar"](opts["Window"])) if "Window" in opts else 2
        if w < 0 or w > 50:
            raise EvalError("opticalflow: Window میان 0 و 50 است")
        lam = float(H["scalar"](opts["Lambda"])) \
            if "Lambda" in opts else 1e-3
        if not np.isfinite(lam) or lam < 0:
            raise EvalError("opticalflow: Lambda نامنفی است")

        # Gradients of the average frame (symmetric in time), It = I2-I1.
        avg = 0.5 * (I1 + I2)
        gy, gx = np.gradient(avg)
        gt = I2 - I1
        sxx = box_sum(gx * gx, w)
        syy = box_sum(gy * gy, w)
        sxy = box_sum(gx * gy, w)
        sxt = box_sum(gx * gt, w)
        syt = box_sum(gy * gt, w)
        # Solve [sxx sxy; sxy syy] [u;v] = -[sxt;syt] per pixel.
        a11 = sxx + lam
        a22 = syy + lam
        det = a11 * a22 - sxy * sxy
        det = np.where(np.abs(det) < 1e-300, 1e-300, det)
        u = (-sxt * a22 + syt * sxy) / det
        v = (-syt * a11 + sxt * sxy) / det
        # Confidence: smaller eigenvalue of the structure tensor.
        tr = sxx + syy
        disc = np.sqrt(np.maximum(0.25 * (sxx - syy) ** 2 + sxy ** 2,
                                  0.0))
        conf = 0.5 * tr - disc
        mag = np.hypot(u, v)
        fields = ["magnitude", "confidence", "meanMagnitude",
                  "maxMagnitude", "meanU", "meanV"]
        row = {
            "magnitude": mag,
            "confidence": conf,
            "meanMagnitude": num(mag.mean()),
            "maxMagnitude": num(mag.max()),
            "meanU": num(u.mean()),
            "meanV": num(v.mean()),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [u, v, info])

    return {"opticalflow": (
        opticalflow,
        "[u, v, info] = opticalflow(I1, I2, 'Window', w, 'Lambda', l)\n"
        "جریان نوری متراکم لوکاس-کاناده: u و v جابه‌جایی افقی و عمودی "
        "هر پیکسل از I1 به I2 به پیکسل است؛ تانسور ساختار روی پنجرهٔ "
        "(2w+1)×(2w+1) جمع می‌شود و Lambda منظم‌ساز تیخونوف است. "
        "info اندازهٔ جریان، نقشهٔ اطمینان (مقدار ویژهٔ کوچک‌تر تانسور؛ "
        "نزدیک صفر یعنی مسئلهٔ روزنه) و میانگین‌ها را دارد.\n"
        "مثال: [X, Y] = meshgrid(1:40, 1:40); "
        "I1 = exp(-((X-20).^2+(Y-20).^2)/50); "
        "I2 = exp(-((X-21).^2+(Y-20).^2)/50); "
        "[u, v] = opticalflow(I1, I2)",
        (-1, 3), "بینایی و صوت")}
