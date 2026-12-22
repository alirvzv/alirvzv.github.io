"""Phase 684: yololike -- YOLO-style grid object detector.

3x3 convolution, average pooling onto a Grid-by-Grid lattice
and a per-cell head predicting objectness plus box offsets;
the cell containing the object centre carries the box loss,
every cell carries objectness BCE.  Decoded boxes with
scores and mean IoU against the targets are returned."""


def register(H):
    FNAME = "yololike"

    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CAT = "یادگیری عمیق"

    def num(x):
        return np.array([[float(x)]])

    # ---- tiny reverse-mode autodiff over 2-D float arrays ----
    class _V:
        __slots__ = ("d", "g", "p")

        def __init__(self, d, p=()):
            self.d = np.asarray(d, dtype=float)
            self.g = np.zeros_like(self.d)
            self.p = p

    def _node(d, p):
        return _V(d, p)

    def const(x):
        return _V(np.asarray(x, dtype=float))

    def _unb(g, shape):
        while g.ndim > len(shape):
            g = g.sum(axis=0)
        for i, s in enumerate(shape):
            if s == 1 and g.shape[i] != 1:
                g = g.sum(axis=i, keepdims=True)
        return g.reshape(shape)

    def mm(a, b):
        return _node(a.d @ b.d, (
            (a, lambda g: g @ b.d.T),
            (b, lambda g: a.d.T @ g)))

    def add(a, b):
        return _node(a.d + b.d, (
            (a, lambda g: _unb(g, a.d.shape)),
            (b, lambda g: _unb(g, b.d.shape))))

    def sub(a, b):
        return _node(a.d - b.d, (
            (a, lambda g: _unb(g, a.d.shape)),
            (b, lambda g: -_unb(g, b.d.shape))))

    def mul(a, b):
        return _node(a.d * b.d, (
            (a, lambda g: _unb(g * b.d, a.d.shape)),
            (b, lambda g: _unb(g * a.d, b.d.shape))))

    def scale(a, s):
        return _node(a.d * s, ((a, lambda g: g * s),))

    def tanh_(a):
        t = np.tanh(a.d)
        return _node(t, ((a, lambda g: g * (1.0 - t * t)),))

    def relu_(a):
        m = a.d > 0
        return _node(a.d * m, ((a, lambda g: g * m),))

    def sigmoid_(a):
        s = 1.0 / (1.0 + np.exp(-np.clip(a.d, -60, 60)))
        return _node(s, ((a, lambda g: g * s * (1.0 - s)),))

    def exp_(a):
        e = np.exp(np.clip(a.d, -60, 60))
        return _node(e, ((a, lambda g: g * e),))

    def softmax_(a):
        z = a.d - a.d.max(axis=1, keepdims=True)
        e = np.exp(z)
        s = e / e.sum(axis=1, keepdims=True)
        return _node(s, ((a, lambda g: s * (g - (g * s).sum(
            axis=1, keepdims=True))),))

    def lnorm(a, gam, bet):
        x = a.d
        mu = x.mean(axis=1, keepdims=True)
        xc = x - mu
        var = (xc * xc).mean(axis=1, keepdims=True)
        inv = 1.0 / np.sqrt(var + 1e-5)
        xh = xc * inv
        d = xh * gam.d + bet.d
        n = x.shape[1]

        def dx(g):
            dxh = g * gam.d
            dvar = (dxh * xc * -0.5 * inv ** 3).sum(
                axis=1, keepdims=True)
            dmu = (dxh * -inv).sum(axis=1, keepdims=True) \
                + dvar * (-2.0 * xc).mean(axis=1, keepdims=True)
            return dxh * inv + dvar * 2.0 * xc / n + dmu / n

        return _node(d, (
            (a, dx),
            (gam, lambda g: (g * xh).sum(axis=0, keepdims=True)),
            (bet, lambda g: g.sum(axis=0, keepdims=True))))

    def emb(e, idx):
        idx = np.asarray(idx)
        def de(g):
            out = np.zeros_like(e.d)
            np.add.at(out, idx, g)
            return out
        return _node(e.d[idx], ((e, de),))

    def gather_r(a, idx):
        idx = np.asarray(idx)
        def da(g):
            out = np.zeros_like(a.d)
            np.add.at(out, idx, g)
            return out
        return _node(a.d[idx], ((a, da),))

    def mean_rows(a):
        n = a.d.shape[0]
        return _node(a.d.mean(axis=0, keepdims=True),
                     ((a, lambda g: np.repeat(g / n, n, axis=0)),))

    def slice_c(a, i, j):
        def da(g):
            out = np.zeros_like(a.d)
            out[:, i:j] = g
            return out
        return _node(a.d[:, i:j], ((a, da),))

    def slice_r(a, i, j):
        def da(g):
            out = np.zeros_like(a.d)
            out[i:j] = g
            return out
        return _node(a.d[i:j], ((a, da),))

    def slice_r2(a):
        def da(g):
            out = np.zeros_like(a.d)
            out[::2] = g
            return out
        return _node(a.d[::2], ((a, da),))

    def cat_c(parts):
        widths = [p.d.shape[1] for p in parts]
        bounds = np.cumsum([0] + widths)
        return _node(np.hstack([p.d for p in parts]), tuple(
            (p, (lambda lo, hi: lambda g: g[:, lo:hi])(
                bounds[i], bounds[i + 1]))
            for i, p in enumerate(parts)))

    def cat_r(parts):
        heights = [p.d.shape[0] for p in parts]
        bounds = np.cumsum([0] + heights)
        return _node(np.vstack([p.d for p in parts]), tuple(
            (p, (lambda lo, hi: lambda g: g[lo:hi])(
                bounds[i], bounds[i + 1]))
            for i, p in enumerate(parts)))

    def repeat_r(a):
        def da(g):
            return g[0::2] + g[1::2]
        return _node(np.repeat(a.d, 2, axis=0), ((a, da),))

    def reshape_(a, shape):
        return _node(a.d.reshape(shape),
                     ((a, lambda g: g.reshape(a.d.shape)),))

    def transp(a):
        return _node(a.d.T, ((a, lambda g: g.T),))

    def ce(logits, targets):
        targets = np.asarray(targets)
        z = logits.d - logits.d.max(axis=1, keepdims=True)
        e = np.exp(z)
        p = e / e.sum(axis=1, keepdims=True)
        n = len(targets)
        loss = -np.log(np.maximum(p[np.arange(n), targets], 1e-300))
        def dl(g):
            out = p.copy()
            out[np.arange(n), targets] -= 1.0
            return out * (g[0, 0] / n)
        return _node(np.array([[loss.mean()]]), ((logits, dl),))

    def mse(a, target):
        diff = a.d - target
        return _node(np.array([[float((diff * diff).mean())]]),
                     ((a, lambda g: 2.0 * diff / diff.size * g[0, 0]),))

    def mse_mask(a, target, mask):
        diff = (a.d - target) * mask
        denom = max(float(mask.sum()), 1.0)
        return _node(
            np.array([[float((diff * diff).sum() / denom)]]),
            ((a, lambda g: 2.0 * diff / denom * g[0, 0]),))

    def bce_logits(a, target, mask=None):
        x = a.d
        if mask is None:
            mask = np.ones_like(x)
        loss = (np.maximum(x, 0) - x * target
                + np.log1p(np.exp(-np.abs(x)))) * mask
        denom = max(float(mask.sum()), 1.0)
        sig = 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))
        return _node(
            np.array([[float(loss.sum() / denom)]]),
            ((a, lambda g: (sig - target) * mask / denom * g[0, 0]),))

    def kl_gauss(mu, lv, coef):
        kl = -0.5 * (1.0 + lv.d - mu.d ** 2 - np.exp(lv.d))
        n = mu.d.shape[0]
        return _node(np.array([[float(kl.sum() / n * coef)]]), (
            (mu, lambda g: mu.d / n * coef * g[0, 0]),
            (lv, lambda g: 0.5 * (np.exp(lv.d) - 1.0) / n
             * coef * g[0, 0])))

    def backward(loss):
        order = []
        seen = set()
        stack = [(loss, False)]
        while stack:
            v, done = stack.pop()
            if done:
                order.append(v)
                continue
            if id(v) in seen:
                continue
            seen.add(id(v))
            stack.append((v, True))
            for parent, _ in v.p:
                stack.append((parent, False))
        loss.g = np.ones_like(loss.d)
        for v in reversed(order):
            for parent, grad_fn in v.p:
                parent.g = parent.g + grad_fn(v.g)

    def zero_grads(params):
        for p in params:
            p.g = np.zeros_like(p.d)

    def make_adam(params):
        state = {"m": [np.zeros_like(p.d) for p in params],
                 "v": [np.zeros_like(p.d) for p in params], "t": 0}

        def step(lr):
            state["t"] += 1
            t = state["t"]
            for i, p in enumerate(params):
                g = np.clip(p.g, -10.0, 10.0)
                state["m"][i] = 0.9 * state["m"][i] + 0.1 * g
                state["v"][i] = 0.999 * state["v"][i] + 0.001 * g * g
                mh = state["m"][i] / (1.0 - 0.9 ** t)
                vh = state["v"][i] / (1.0 - 0.999 ** t)
                p.d = p.d - lr * mh / (np.sqrt(vh) + 1e-8)
            zero_grads(params)
        return step

    def param(rng, shape):
        fan = shape[0] + shape[1]
        return _V(rng.normal(0.0, np.sqrt(2.0 / fan), shape))

    def bias(shape):
        return _V(np.zeros(shape))

    def linear(x, w, b):
        return add(mm(x, w), b)

    def train(epochs, lr, params, loss_fn):
        step = make_adam(params)
        history = []
        for _ in range(epochs):
            loss = loss_fn()
            history.append(float(loss.d[0, 0]))
            backward(loss)
            step(lr)
        return history

    # ---- input handling ----
    def mat(v, what):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{FNAME}: {what} ماتریس عددی است") \
                from None
        if isinstance(a, str) or not isinstance(a, np.ndarray):
            raise EvalError(f"{FNAME}: {what} ماتریس عددی است")
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"{FNAME}: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"{FNAME}: {what} ماتریس ناتهی است")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{FNAME}: {what} مقدار نامتناهی دارد")
        if a.size > 400000:
            raise EvalError(f"{FNAME}: {what} بیش از 400000 درایه دارد")
        return a

    def labels_of(v, n):
        y = mat(v, "y")
        if min(y.shape) != 1 or y.size != n:
            raise EvalError(f"{FNAME}: y بردار برچسب با {n} درایه است")
        y = y.ravel()
        if np.any(y != np.round(y)) or np.any(y < 1):
            raise EvalError(f"{FNAME}: برچسب‌ها عدد صحیح مثبت‌اند")
        classes = np.unique(y)
        if len(classes) < 2:
            raise EvalError(f"{FNAME}: دست‌کم دو کلاس لازم است")
        targets = np.searchsorted(classes, y)
        return y, classes, targets

    def opt_int(opts, name, default, lo, hi):
        if name not in opts:
            return default
        v = float(H["scalar"](opts[name]))
        if v != int(v) or not lo <= v <= hi:
            raise EvalError(
                f"{FNAME}: {name} عدد صحیح میان {lo} و {hi} است")
        return int(v)

    def opt_float(opts, name, default, lo, hi):
        if name not in opts:
            return default
        v = float(H["scalar"](opts[name]))
        if not lo < v < hi:
            raise EvalError(f"{FNAME}: {name} میان {lo} و {hi} است")
        return v

    def common_opts(opts, epochs=300, lr=0.01):
        return (opt_int(opts, "Epochs", epochs, 1, 5000),
                opt_float(opts, "LearningRate", lr, 0.0, 1.0),
                opt_int(opts, "Seed", 1, 0, 2 ** 31 - 1))

    def info_struct(fields):
        return StructArray(list(fields), [[fields]])

    def classify_info(history, prob, targets, extra):
        pred = np.argmax(prob, axis=1)
        fields = {
            "loss": num(history[-1]),
            "lossHistory": np.array([history]),
            "accuracy": num(np.mean(pred == targets)),
            "epochs": num(len(history)),
        }
        fields.update(extra)
        return fields


    OPTS = ["ImageSize", "Grid", "Filters", "Epochs",
            "LearningRate", "Seed"]

    def yololike(it, a):
        if len(a) < 2:
            raise EvalError("yololike: [boxes, info] = "
                            "yololike(X, Y, 'ImageSize', [h w])")
        X = mat(a[0], "X")
        Y = mat(a[1], "Y")
        n = X.shape[0]
        if Y.shape != (n, 4):
            raise EvalError("yololike: Y ماتریس n در 4 با ستون‌های "
                            "[cx cy w h] نرمال است")
        if np.any(Y <= 0) or np.any(Y > 1):
            raise EvalError("yololike: مختصات Y میان 0 و 1 است")
        if n > 512:
            raise EvalError("yololike: حداکثر 512 تصویر")
        opts = H["name_value"]("yololike", list(a[2:]), OPTS)
        epochs, lr, seed = common_opts(opts, 400, 0.005)
        grid = opt_int(opts, "Grid", 4, 1, 16)
        filters = opt_int(opts, "Filters", 16, 1, 64)
        if "ImageSize" in opts:
            sz = mat(opts["ImageSize"], "ImageSize").ravel()
            if sz.size != 2 or np.any(sz != np.round(sz)) \
                    or np.any(sz < 3):
                raise EvalError("yololike: ImageSize برابر [h w] "
                                "است")
            hgt, wid = int(sz[0]), int(sz[1])
        else:
            side = int(round(np.sqrt(X.shape[1])))
            if side * side != X.shape[1]:
                raise EvalError("yololike: ImageSize لازم است")
            hgt = wid = side
        if hgt * wid != X.shape[1]:
            raise EvalError("yololike: ستون‌های X باید h*w باشد")
        rng = np.random.default_rng(seed)
        imgs = np.pad(X.reshape(n, hgt, wid),
                      ((0, 0), (1, 1), (1, 1)))
        cols = np.empty((n * hgt * wid, 9))
        for i in range(hgt):
            for j in range(wid):
                patch = imgs[:, i:i + 3, j:j + 3].reshape(n, 9)
                cols[(np.arange(n) * hgt + i) * wid + j] = patch
        # grid pooling index lists: cells average their pixels
        cell_pixels = [[] for _ in range(n * grid * grid)]
        for s in range(n):
            for i in range(hgt):
                for j in range(wid):
                    cell = (min(int(i * grid / hgt), grid - 1)
                            * grid
                            + min(int(j * grid / wid), grid - 1))
                    cell_pixels[s * grid * grid + cell].append(
                        (s * hgt + i) * wid + j)

        def pool_avg(feat):
            out = np.zeros((len(cell_pixels), feat.d.shape[1]))
            for row, pixels in enumerate(cell_pixels):
                if pixels:
                    out[row] = feat.d[pixels].mean(axis=0)

            def dfeat(g):
                grad = np.zeros_like(feat.d)
                for row, pixels in enumerate(cell_pixels):
                    if pixels:
                        np.add.at(grad, pixels,
                                  g[row] / len(pixels))
                return grad

            return _node(out, ((feat, dfeat),))

        # targets per cell
        obj_t = np.zeros((n * grid * grid, 1))
        box_t = np.zeros((n * grid * grid, 4))
        box_mask = np.zeros((n * grid * grid, 4))
        for s in range(n):
            cx, cy, w, h = Y[s]
            cell_x = min(int(cx * grid), grid - 1)
            cell_y = min(int(cy * grid), grid - 1)
            row = s * grid * grid + cell_y * grid + cell_x
            obj_t[row, 0] = 1.0
            box_t[row] = [cx * grid - cell_x, cy * grid - cell_y,
                          w, h]
            box_mask[row] = 1.0
        W = param(rng, (9, filters)); b = bias((1, filters))
        Wo = param(rng, (filters, 5)); bo = bias((1, 5))
        params = [W, b, Wo, bo]
        cols_v = const(cols)

        def forward():
            feat = relu_(linear(cols_v, W, b))
            cells = pool_avg(feat)
            return linear(cells, Wo, bo)

        def loss_fn():
            out = forward()
            obj = slice_c(out, 0, 1)
            box = sigmoid_(slice_c(out, 1, 5))
            return add(bce_logits(obj, obj_t),
                       scale(mse_mask(box, box_t, box_mask), 5.0))

        history = train(epochs, lr, params, loss_fn)
        out = forward().d.reshape(n, grid * grid, 5)
        boxes = np.zeros((n, 5))
        ious = np.zeros(n)
        for s in range(n):
            score = 1.0 / (1.0 + np.exp(-out[s, :, 0]))
            cell = int(np.argmax(score))
            cell_y, cell_x = divmod(cell, grid)
            tx, ty, w, h = 1.0 / (1.0 + np.exp(-out[s, cell, 1:5]))
            cx = (cell_x + tx) / grid
            cy = (cell_y + ty) / grid
            boxes[s] = [cx, cy, w, h, score[cell]]
            gx, gy, gw, gh = Y[s]
            x1 = max(cx - w / 2, gx - gw / 2)
            x2 = min(cx + w / 2, gx + gw / 2)
            y1 = max(cy - h / 2, gy - gh / 2)
            y2 = min(cy + h / 2, gy + gh / 2)
            inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            union = w * h + gw * gh - inter
            ious[s] = inter / union if union > 0 else 0.0
        fields = {
            "loss": num(history[-1]),
            "lossHistory": np.array([history]),
            "meanIou": num(np.mean(ious)),
            "iou": ious.reshape(1, -1),
            "grid": num(grid),
            "epochs": num(epochs),
            "nParams": num(sum(p.d.size for p in params)),
        }
        return multi_out(it, [boxes, info_struct(fields)])

    return {"yololike": (
        yololike,
        "[boxes, info] = yololike(X, Y, 'ImageSize', [h w], 'Grid', 4, "
        "'Filters', 16, 'Epochs', 400)\n"
        "آشکارساز شیء سبک YOLO: کانولوشن 3 در 3، تجمیع روی شبکهٔ "
        "Grid در Grid و سر پیش‌بینی شیءبودن و جعبه در هر خانه؛ خانهٔ "
        "مسئول مرکز شیء زیان جعبه می‌گیرد و بقیه فقط شیءبودن. Y "
        "جعبهٔ نرمال [cx cy w h] و boxes جعبهٔ رمزگشایی‌شده با نمره "
        "است؛ info میانگین IoU را می‌دهد.\n"
        "مثال: X = zeros(2, 64); X(1, 10:12) = 1; X(2, 40:42) = 1; "
        "Y = [0.2 0.2 0.3 0.3; 0.6 0.6 0.3 0.3]; "
        "[boxes, info] = yololike(X, Y, 'Epochs', 40)",
        (-1, 2), CAT)}
