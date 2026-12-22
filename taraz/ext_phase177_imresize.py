"""Phase 177: imresize / imrotate for grayscale images.

Pixel-centre mapping: output pixel i samples the input at
(i + 0.5)/scale - 0.5 (resize) and the inverse rotation about the
image centre (rotate, positive angle = counter-clockwise, as in
MATLAB). Methods: 'nearest' and 'bilinear'; outside the input the
value is 0 for rotate and edge-clamped for resize.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]

    def image(name, v):
        arr = H["as_array"](v)
        if isinstance(arr, str) or arr.ndim != 2 or arr.size == 0:
            raise EvalError(
                f"{name}: تصویر خاکستری دوبعدی ناتهی می‌خواهد")
        if np.iscomplexobj(arr) or not np.all(np.isfinite(arr)):
            raise EvalError(f"{name}: تصویر حقیقی و متناهی است")
        return np.asarray(arr, dtype=float)

    def method_of(name, v, default="bilinear"):
        if v is None:
            return default
        m = text_of(v)
        if m is None or m.strip().lower() not in (
                "nearest", "bilinear"):
            raise EvalError(
                f"{name}: روش 'nearest' یا 'bilinear' است")
        return m.strip().lower()

    def sample(img, rows, cols, method, fill):
        """Sample img at float (rows, cols) grids."""
        h, w = img.shape
        if method == "nearest":
            ri = np.round(rows).astype(int)
            ci = np.round(cols).astype(int)
            if fill is None:  # clamp to edge
                ri = np.clip(ri, 0, h - 1)
                ci = np.clip(ci, 0, w - 1)
                return img[ri, ci]
            ok = (ri >= 0) & (ri < h) & (ci >= 0) & (ci < w)
            out = np.full(rows.shape, fill, dtype=float)
            out[ok] = img[ri[ok], ci[ok]]
            return out
        r0 = np.floor(rows).astype(int)
        c0 = np.floor(cols).astype(int)
        fr = rows - r0
        fc = cols - c0
        out = np.zeros(rows.shape, dtype=float)
        for dr, wr in ((0, 1 - fr), (1, fr)):
            for dc, wc in ((0, 1 - fc), (1, fc)):
                ri, ci = r0 + dr, c0 + dc
                weight = wr * wc
                if fill is None:
                    vals = img[np.clip(ri, 0, h - 1),
                               np.clip(ci, 0, w - 1)]
                    out += weight * vals
                else:
                    ok = (ri >= 0) & (ri < h) & (ci >= 0) & (ci < w)
                    vals = np.where(
                        ok, img[np.clip(ri, 0, h - 1),
                                np.clip(ci, 0, w - 1)], fill)
                    out += weight * vals
        return out

    def imresize(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "imresize دو یا سه ورودی می‌خواهد: "
                "J = imresize(I, 2) یا imresize(I, [64 64], "
                "'bilinear')")
        img = image("imresize", a[0])
        method = method_of("imresize", a[2] if len(a) == 3 else None)
        spec = H["as_array"](a[1])
        if isinstance(spec, str) or spec.size not in (1, 2):
            raise EvalError(
                "imresize: مقیاس عدد مثبت یا [سطر ستون] است")
        h, w = img.shape
        if spec.size == 1:
            scale = float(spec.ravel()[0])
            if not scale > 0:
                raise EvalError("imresize: مقیاس باید مثبت باشد")
            out_h = max(1, int(round(h * scale)))
            out_w = max(1, int(round(w * scale)))
        else:
            dims = spec.ravel()
            if np.any(dims != np.round(dims)) or np.any(dims < 1):
                raise EvalError(
                    "imresize: ابعاد خروجی صحیح مثبت است")
            out_h, out_w = int(dims[0]), int(dims[1])
        rows = (np.arange(out_h) + 0.5) * (h / out_h) - 0.5
        cols = (np.arange(out_w) + 0.5) * (w / out_w) - 0.5
        rr, cc = np.meshgrid(rows, cols, indexing="ij")
        return sample(img, rr, cc, method, fill=None)

    def imrotate(it, a):
        if len(a) not in (2, 3, 4):
            raise EvalError(
                "imrotate دو تا چهار ورودی می‌خواهد: "
                "J = imrotate(I, 30, 'bilinear', 'loose')")
        img = image("imrotate", a[0])
        angle = float(H["scalar"](a[1]))
        if not np.isfinite(angle):
            raise EvalError("imrotate: زاویه متناهی است (درجه)")
        method = method_of("imrotate", a[2] if len(a) >= 3 else None)
        bbox = "loose"
        if len(a) == 4:
            b = text_of(a[3])
            if b is None or b.strip().lower() not in ("loose", "crop"):
                raise EvalError(
                    "imrotate: bbox یکی از 'loose' و 'crop' است")
            bbox = b.strip().lower()
        h, w = img.shape
        theta = np.deg2rad(angle)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        if bbox == "crop":
            out_h, out_w = h, w
        else:
            out_w = int(np.ceil(abs(w * cos_t) + abs(h * sin_t)
                                - 1e-9))
            out_h = int(np.ceil(abs(w * sin_t) + abs(h * cos_t)
                                - 1e-9))
        # Inverse map: output centre-relative (x right, y up) back
        # to input coordinates. Rows grow downward, hence signs.
        cols = np.arange(out_w) - (out_w - 1) / 2
        rows = np.arange(out_h) - (out_h - 1) / 2
        cc, rr = np.meshgrid(cols, rows)
        x_in = cos_t * cc - sin_t * rr
        y_in = sin_t * cc + cos_t * rr
        src_cols = x_in + (w - 1) / 2
        src_rows = y_in + (h - 1) / 2
        return sample(img, src_rows, src_cols, method, fill=0.0)

    cat = "پردازش تصویر"
    return {
        "imresize": (imresize,
                     "J = imresize(I, scale)  یا  imresize(I, [rows cols], 'nearest')\n"
                     "تصویر خاکستری را با نگاشت مرکز پیکسل تغییر اندازه می‌دهد؛ روش 'bilinear' (پیش‌فرض) یا 'nearest' و لبه‌ها گیره می‌شوند.\n"
                     "مثال: J = imresize([0 10; 20 30], 2, 'nearest')",
                     (-1, 1), cat),
        "imrotate": (imrotate,
                     "J = imrotate(I, angle)  یا  imrotate(I, angle, 'bilinear', 'crop')\n"
                     "تصویر خاکستری را angle درجه پادساعتگرد می‌چرخاند؛ 'loose' (پیش‌فرض) بوم را بزرگ می‌کند تا چیزی نبرد و 'crop' اندازه را نگه می‌دارد؛ بیرون تصویر صفر است.\n"
                     "مثال: J = imrotate([0 10; 20 30], 90, 'nearest')",
                     (-1, 1), cat),
    }
