"""Phase 671: cnn -- convolutional neural network classifier.

One valid-convolution layer (im2col, stride 1, optional zero
padding) with ReLU, flattened feature maps and a softmax head,
trained full-batch with Adam and exact backpropagation through
the convolution.  Rows of X are row-major h-by-w images."""


def register(H):
    FNAME = "cnn"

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


    OPTS = ["ImageSize", "Filters", "KernelSize", "Padding",
            "Epochs", "LearningRate", "Seed"]

    def cnn(it, a):
        if len(a) < 2:
            raise EvalError("cnn: [pred, prob, info] = cnn(X, y, "
                            "'ImageSize', [h w])")
        X = mat(a[0], "X")
        n = X.shape[0]
        if n > 2000:
            raise EvalError("cnn: حداکثر 2000 تصویر")
        _, classes, targets = labels_of(a[1], n)
        opts = H["name_value"]("cnn", list(a[2:]), OPTS)
        epochs, lr, seed = common_opts(opts, 300, 0.01)
        filters = opt_int(opts, "Filters", 8, 1, 64)
        k = opt_int(opts, "KernelSize", 3, 1, 15)
        pad = opt_int(opts, "Padding", 0, 0, 7)
        if "ImageSize" in opts:
            sz = mat(opts["ImageSize"], "ImageSize").ravel()
            if sz.size != 2 or np.any(sz != np.round(sz)) \
                    or np.any(sz < 1):
                raise EvalError("cnn: ImageSize برابر [h w] است")
            hgt, wid = int(sz[0]), int(sz[1])
        else:
            side = int(round(np.sqrt(X.shape[1])))
            if side * side != X.shape[1]:
                raise EvalError("cnn: ImageSize لازم است؛ ستون‌های "
                                "X مربع کامل نیست")
            hgt = wid = side
        if hgt * wid != X.shape[1]:
            raise EvalError("cnn: ستون‌های X باید h*w باشد")
        oh, ow = hgt + 2 * pad - k + 1, wid + 2 * pad - k + 1
        if oh < 1 or ow < 1:
            raise EvalError("cnn: KernelSize از تصویر بزرگ‌تر است")
        rng = np.random.default_rng(seed)
        imgs = X.reshape(n, hgt, wid)
        if pad:
            imgs = np.pad(imgs, ((0, 0), (pad, pad), (pad, pad)))
        # im2col: rows are (sample, out_row, out_col), cols kernel taps
        cols = np.empty((n * oh * ow, k * k))
        for i in range(oh):
            for j in range(ow):
                patch = imgs[:, i:i + k, j:j + k].reshape(n, k * k)
                cols[(np.arange(n) * oh + i) * ow + j] = patch
        cols_v = const(cols)
        W = param(rng, (k * k, filters))
        b = bias((1, filters))
        flat = oh * ow * filters
        Wo = param(rng, (flat, len(classes)))
        bo = bias((1, len(classes)))
        params = [W, b, Wo, bo]

        def forward():
            feat = relu_(linear(cols_v, W, b))
            return linear(reshape_(feat, (n, flat)), Wo, bo)

        history = train(epochs, lr, params,
                        lambda: ce(forward(), targets))
        prob = softmax_(forward()).d
        pred = classes[np.argmax(prob, axis=1)].reshape(-1, 1)
        fields = classify_info(history, prob, targets, {
            "filters": W.d.T.copy(),
            "featureSize": np.array([[oh, ow]], dtype=float),
            "classes": classes.reshape(1, -1),
            "nParams": num(sum(p.d.size for p in params)),
        })
        return multi_out(it, [pred, prob, info_struct(fields)])

    return {"cnn": (
        cnn,
        "[pred, prob, info] = cnn(X, y, 'ImageSize', [h w], "
        "'Filters', 8, 'KernelSize', 3, 'Padding', 0, 'Epochs', 300)\n"
        "شبکهٔ کانولوشنی واقعی: هر سطر X یک تصویر h در w است؛ لایهٔ "
        "کانولوشن با im2col و ReLU و سپس لایهٔ چگال softmax با Adam و "
        "پس‌انتشار کامل آموزش می‌بیند. pred برچسب، prob احتمال کلاس‌ها "
        "و info زیان، دقت، تاریخچهٔ زیان و فیلترهای آموخته‌شده است.\n"
        "مثال: X = [0 1 0 0 1 0 0 1 0; 0 0 0 1 1 1 0 0 0; "
        "0 1 0 0 1 0 0 1 0; 0 0 0 1 1 1 0 0 0]; "
        "[pred, prob, info] = cnn(X, [1;2;1;2], 'Epochs', 60)",
        (-1, 3), CAT)}
