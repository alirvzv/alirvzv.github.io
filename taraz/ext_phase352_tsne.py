"""Phase 352: tsne - exact t-SNE dimensionality reduction.

Per-point Gaussian bandwidths by binary search on perplexity,
symmetrised joint probabilities, Student-t low-dimensional
similarities, gradient descent with momentum and early
exaggeration, PCA initialisation (deterministic given Seed).
Exact O(n^2); n is capped.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    scalar = H["scalar"]
    StructArray = H["StructArray"]

    def err(msg):
        raise EvalError(msg)

    def num(x):
        return np.array([[float(x)]])

    def matrix(name, v, what="X"):
        if text_of(v) is not None:
            err(f"{name}: {what} ماتریس عددی است، نه رشته")
        try:
            a = as_array(v)
        except EvalError:
            err(f"{name}: {what} ماتریس عددی است")
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.shape[0] == 0 or a.shape[1] == 0:
            err(f"{name}: {what} ماتریس دادهٔ ناتهی است "
                "(هر سطر یک مشاهده)")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err(f"{name}: {what} باید حقیقی باشد")
            a = a.real
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            err(f"{name}: {what} باید متناهی باشد (NaN و Inf نه)")
        return a

    def tsne(it, a):
        if len(a) < 1:
            err("tsne یک ورودی می‌خواهد: Y = tsne(X)")
        X = matrix("tsne", a[0])
        n, p = X.shape
        if n < 4:
            err("tsne: دست‌کم 4 مشاهده لازم است")
        if n > 2000:
            err("tsne: روش دقیق O(n^2) برای بیش از 2000 مشاهده "
                "اجرا نمی‌شود؛ نمونه بگیر")
        opts = name_value(
            "tsne", list(a[1:]),
            ["NumDimensions", "Perplexity", "MaxIter", "LearnRate",
             "Exaggeration", "Seed", "Standardize"])
        dims = 2
        if "NumDimensions" in opts:
            try:
                v = float(scalar(opts["NumDimensions"]))
            except EvalError:
                err("tsne: NumDimensions عدد صحیح مثبت است")
            if v != int(v) or v < 1 or v > 3:
                err("tsne: NumDimensions میان 1 و 3 است")
            dims = int(v)
        perplexity = 30.0
        if "Perplexity" in opts:
            try:
                perplexity = float(scalar(opts["Perplexity"]))
            except EvalError:
                err("tsne: Perplexity عدد مثبت است")
            if not perplexity > 0:
                err("tsne: Perplexity عدد مثبت است")
        if perplexity >= n:
            err("tsne: Perplexity از شمار مشاهده‌ها کوچک‌تر باشد")
        max_iter = 1000
        if "MaxIter" in opts:
            try:
                v = float(scalar(opts["MaxIter"]))
            except EvalError:
                err("tsne: MaxIter عدد صحیح مثبت است")
            if v != int(v) or v < 1:
                err("tsne: MaxIter عدد صحیح مثبت است")
            max_iter = int(v)
        learn_rate = max(n / 12.0, 10.0)
        if "LearnRate" in opts:
            try:
                learn_rate = float(scalar(opts["LearnRate"]))
            except EvalError:
                err("tsne: LearnRate عدد مثبت است")
            if not learn_rate > 0:
                err("tsne: LearnRate عدد مثبت است")
        exaggeration = 12.0
        if "Exaggeration" in opts:
            try:
                exaggeration = float(scalar(opts["Exaggeration"]))
            except EvalError:
                err("tsne: Exaggeration عدد دست‌کم 1 است")
            if exaggeration < 1:
                err("tsne: Exaggeration عدد دست‌کم 1 است")
        seed = 0
        if "Seed" in opts:
            try:
                v = float(scalar(opts["Seed"]))
            except EvalError:
                err("tsne: Seed عدد صحیح نامنفی است")
            if v != int(v) or v < 0:
                err("tsne: Seed عدد صحیح نامنفی است")
            seed = int(v)
        standardize = False
        if "Standardize" in opts:
            v = opts["Standardize"]
            t = text_of(v)
            if t is not None:
                if t.strip().lower() in ("true", "on", "yes"):
                    standardize = True
                elif t.strip().lower() in ("false", "off", "no"):
                    standardize = False
                else:
                    err("tsne: Standardize یا true است یا false")
            else:
                try:
                    standardize = bool(scalar(v))
                except EvalError:
                    err("tsne: Standardize یا true است یا false")
        Xw = X.copy()
        if standardize:
            sd = Xw.std(axis=0, ddof=1)
            if np.any(sd == 0):
                err("tsne: ستون ثابت با Standardize معنا ندارد")
            Xw = (Xw - Xw.mean(axis=0)) / sd
        # Squared distances and per-point bandwidths (binary search
        # on entropy = log perplexity).
        sq = np.sum(Xw ** 2, axis=1)
        D2 = np.maximum(sq[:, None] + sq[None, :]
                        - 2.0 * (Xw @ Xw.T), 0.0)
        np.fill_diagonal(D2, 0.0)
        target_entropy = np.log(perplexity)
        Pcond = np.zeros((n, n))
        for i in range(n):
            beta = 1.0
            beta_min, beta_max = -np.inf, np.inf
            Di = D2[i].copy()
            Di[i] = np.inf
            for _ in range(50):
                Pi = np.exp(-Di * beta)
                Pi[i] = 0.0
                sum_pi = Pi.sum()
                if sum_pi == 0:
                    beta /= 2.0
                    continue
                Pi /= sum_pi
                entropy = np.log(sum_pi) + beta * float(
                    np.sum(Di[np.isfinite(Di)] * Pi[np.isfinite(Di)]))
                diff = entropy - target_entropy
                if abs(diff) < 1e-5:
                    break
                if diff > 0:
                    beta_min = beta
                    beta = beta * 2.0 if beta_max == np.inf \
                        else 0.5 * (beta + beta_max)
                else:
                    beta_max = beta
                    beta = beta / 2.0 if beta_min == -np.inf \
                        else 0.5 * (beta + beta_min)
            Pcond[i] = Pi
        P = (Pcond + Pcond.T) / (2.0 * n)
        P = np.maximum(P, 1e-12)
        # PCA initialisation, scaled to small variance, plus a
        # seeded jitter so identical points can separate.
        rng = np.random.default_rng(seed)
        Xc = Xw - Xw.mean(axis=0)
        if p >= dims and np.linalg.matrix_rank(Xc) >= 1:
            _, _, vt = np.linalg.svd(Xc, full_matrices=False)
            Y = Xc @ vt[:dims].T
            if Y.shape[1] < dims:
                Y = np.column_stack(
                    [Y, np.zeros((n, dims - Y.shape[1]))])
            scale = np.std(Y)
            Y = Y / scale * 1e-4 if scale > 0 else \
                rng.normal(0, 1e-4, size=(n, dims))
        else:
            Y = rng.normal(0, 1e-4, size=(n, dims))
        Y = Y + rng.normal(0, 1e-7, size=(n, dims))
        velocity = np.zeros_like(Y)
        gains = np.ones_like(Y)
        exaggerate_until = min(250, max_iter // 4) \
            if exaggeration > 1 else 0
        loss = float("nan")
        for iteration in range(1, max_iter + 1):
            sqy = np.sum(Y ** 2, axis=1)
            Dy2 = np.maximum(sqy[:, None] + sqy[None, :]
                             - 2.0 * (Y @ Y.T), 0.0)
            num_q = 1.0 / (1.0 + Dy2)
            np.fill_diagonal(num_q, 0.0)
            Q = np.maximum(num_q / num_q.sum(), 1e-12)
            P_use = P * exaggeration \
                if iteration <= exaggerate_until else P
            # Gradient: 4 * sum_j (P-Q) * num_q * (y_i - y_j)
            PQ = (P_use - Q) * num_q
            grad = 4.0 * (np.sum(PQ, axis=1)[:, None] * Y
                          - PQ @ Y)
            # Adaptive gains (Jacobs): grow when the gradient sign
            # disagrees with the velocity, shrink otherwise.
            gains = np.where(
                np.sign(grad) != np.sign(velocity),
                gains + 0.2, gains * 0.8)
            gains = np.maximum(gains, 0.01)
            momentum = 0.5 if iteration <= exaggerate_until else 0.8
            velocity = momentum * velocity \
                - learn_rate * gains * grad
            Y = Y + velocity
            Y = Y - Y.mean(axis=0)
            if iteration == max_iter or iteration % 50 == 0:
                sqy = np.sum(Y ** 2, axis=1)
                Dy2 = np.maximum(sqy[:, None] + sqy[None, :]
                                 - 2.0 * (Y @ Y.T), 0.0)
                num_q = 1.0 / (1.0 + Dy2)
                np.fill_diagonal(num_q, 0.0)
                Q = np.maximum(num_q / num_q.sum(), 1e-12)
                loss = float(np.sum(P * np.log(P / Q)))
        info = StructArray(
            ["Loss", "Perplexity", "NumDimensions", "Iterations",
             "LearnRate"],
            [[{"Loss": num(loss), "Perplexity": num(perplexity),
               "NumDimensions": num(dims),
               "Iterations": num(max_iter),
               "LearnRate": num(learn_rate)}]])
        return multi_out(it, [Y, num(loss), info])

    return {"tsne": (tsne,
                     "[Y, loss, info] = tsne(X, 'Perplexity', 30, "
                     "'NumDimensions', 2)\n"
                     "کاهش بعد t-SNE دقیق: پهنای باند هر نقطه با "
                     "جست‌وجوی دودویی روی Perplexity، اغراق آغازین "
                     "Exaggeration (پیش‌فرض 12) و تکانه و بهرهٔ "
                     "تطبیقی؛ آغاز از PCA با Seed تکرارپذیر "
                     "(پیش‌فرض 0). loss واگرایی KL نهایی است. "
                     "گزینه‌ها: MaxIter، LearnRate، Standardize. "
                     "روش O(n^2) است و n تا 2000 پذیرفته می‌شود.\n"
                     "مثال: Y = tsne([0 0;0 1;1 0;1 1;9 9;9 8;8 9;"
                     "8 8], 'Perplexity', 3)",
                     (-1, 3), "یادگیری ماشین")}
