"""Phase 681: diffusion -- DDPM generative model.

Linear beta schedule, MLP epsilon-prediction denoiser with
sinusoidal time features on standardised data, exact
backpropagation and Adam, and ancestral reverse sampling
with the posterior variance.  The schedule, cumulative
alphas, loss and sample moments are reported."""


def register(H):
    FNAME = "diffusion"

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


    OPTS = ["Timesteps", "Hidden", "Samples", "BetaStart",
            "BetaEnd", "Epochs", "LearningRate", "Seed"]

    def diffusion(it, a):
        if len(a) < 1:
            raise EvalError("diffusion: [samples, info] = "
                            "diffusion(X)")
        X = mat(a[0], "X")
        n, d = X.shape
        if n < 16:
            raise EvalError("diffusion: دست‌کم 16 نمونه لازم است")
        opts = H["name_value"]("diffusion", list(a[1:]), OPTS)
        epochs, lr, seed = common_opts(opts, 600, 0.001)
        steps = opt_int(opts, "Timesteps", 50, 5, 500)
        hidden = opt_int(opts, "Hidden", 64, 4, 256)
        n_samples = opt_int(opts, "Samples", n, 1, 5000)
        beta0 = opt_float(opts, "BetaStart", 0.0001, 0.0, 0.5)
        beta1 = opt_float(opts, "BetaEnd", 0.02, 0.0, 0.5)
        if beta1 <= beta0:
            raise EvalError("diffusion: BetaEnd بزرگ‌تر از "
                            "BetaStart است")
        betas = np.linspace(beta0, beta1, steps)
        alphas = 1.0 - betas
        alpha_bar = np.cumprod(alphas)
        mu_x = X.mean(axis=0)
        sd_x = X.std(axis=0)
        sd_x[sd_x == 0] = 1.0
        Z = (X - mu_x) / sd_x
        rng = np.random.default_rng(seed)
        n_time = 8
        W1 = param(rng, (d + n_time, hidden)); b1 = bias((1, hidden))
        W2 = param(rng, (hidden, hidden)); b2 = bias((1, hidden))
        W3 = param(rng, (hidden, d)); b3 = bias((1, d))
        params = [W1, b1, W2, b2, W3, b3]

        def time_feats(t_idx):
            frac = (t_idx + 1.0) / steps
            feats = []
            for k in range(n_time // 2):
                feats.append(np.sin(2 * np.pi * (2 ** k) * frac))
                feats.append(np.cos(2 * np.pi * (2 ** k) * frac))
            return np.array(feats).T

        def denoise(x_v, t_idx):
            inp = cat_c([x_v, const(time_feats(t_idx))])
            h = relu_(linear(inp, W1, b1))
            h = relu_(linear(h, W2, b2))
            return linear(h, W3, b3)

        def loss_fn():
            t_idx = rng.integers(0, steps, size=n)
            eps = rng.normal(size=(n, d))
            ab = alpha_bar[t_idx][:, None]
            x_t = np.sqrt(ab) * Z + np.sqrt(1.0 - ab) * eps
            return mse(denoise(const(x_t), t_idx), eps)

        history = train(epochs, lr, params, loss_fn)
        x = rng.normal(size=(n_samples, d))
        for t in range(steps - 1, -1, -1):
            eps_pred = denoise(const(x),
                               np.full(n_samples, t)).d
            mean = (x - betas[t] / np.sqrt(1.0 - alpha_bar[t])
                    * eps_pred) / np.sqrt(alphas[t])
            if t > 0:
                var = betas[t] * (1.0 - alpha_bar[t - 1]) \
                    / (1.0 - alpha_bar[t])
                x = mean + np.sqrt(var) * rng.normal(
                    size=(n_samples, d))
            else:
                x = mean
        samples = x * sd_x + mu_x
        fields = {
            "loss": num(history[-1]),
            "lossHistory": np.array([history]),
            "betas": betas.reshape(1, -1),
            "alphasCumprod": alpha_bar.reshape(1, -1),
            "dataMean": X.mean(axis=0).reshape(1, -1),
            "sampleMean": samples.mean(axis=0).reshape(1, -1),
            "dataStd": X.std(axis=0).reshape(1, -1),
            "sampleStd": samples.std(axis=0).reshape(1, -1),
            "epochs": num(epochs),
            "timesteps": num(steps),
            "nParams": num(sum(p.d.size for p in params)),
        }
        return multi_out(it, [samples, info_struct(fields)])

    return {"diffusion": (
        diffusion,
        "[samples, info] = diffusion(X, 'Timesteps', 50, 'Hidden', 64, "
        "'Epochs', 600, 'Samples', n)\n"
        "مدل انتشار DDPM: برنامهٔ خطی بتا از BetaStart تا BetaEnd، "
        "نوفه‌زدای MLP با ویژگی زمانی سینوسی نوفهٔ افزوده را پیش‌بینی "
        "می‌کند و نمونه‌برداری وارونه با واریانس پسین انجام می‌شود؛ "
        "داده استاندارد می‌شود. info بتا‌ها، حاصل‌ضرب انباشتهٔ آلفا، "
        "زیان و گشتاور نمونه‌هاست.\n"
        "مثال: X = repmat([1 0; 1.2 0.2; 0.8 -0.2; 1.1 0.1], 5, 1); "
        "[samples, info] = diffusion(X, 'Epochs', 60, 'Timesteps', 20)",
        (-1, 2), CAT)}
