"""Phase 360: fitnet - multilayer perceptron regression.

Backpropagation with Adam (default) or momentum SGD, tanh / relu /
sigmoid hidden activations, input and target standardisation,
L2 weight decay, a validation split with early stopping that
restores the best weights.  Deterministic given Seed.
predictNet is the companion predictor.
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
    CellArray = H["CellArray"]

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

    def get_model(name, v, typ):
        if not isinstance(v, StructArray) or v.size != 1 \
                or "ModelType" not in v.fields \
                or v.data[0][0].get("ModelType") != typ:
            err(f"{name}: ورودی نخست مدل {typ} است")
        return v.data[0][0]

    def activate(z, act):
        if act == "tanh":
            return np.tanh(z)
        if act == "relu":
            return np.maximum(z, 0.0)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    def activate_grad(a_out, act):
        if act == "tanh":
            return 1.0 - a_out ** 2
        if act == "relu":
            return (a_out > 0).astype(float)
        return a_out * (1.0 - a_out)

    def forward(weights, biases, X, act):
        acts = [X]
        h = X
        for li in range(len(weights) - 1):
            h = activate(h @ weights[li] + biases[li], act)
            acts.append(h)
        out = h @ weights[-1] + biases[-1]
        acts.append(out)
        return out, acts

    def fitnet(it, a):
        if len(a) < 2:
            err("fitnet دو ورودی می‌خواهد: "
                "net = fitnet(X, y, [10])")
        X = matrix("fitnet", a[0])
        n, p = X.shape
        ya = matrix("fitnet", a[1], "y")
        if ya.shape[0] != n:
            err("fitnet: y به شمار سطرهای X باشد")
        y = ya
        q = y.shape[1]
        rest = list(a[2:])
        hidden = [10]
        if rest and text_of(rest[0]) is None:
            hv = matrix("fitnet", rest.pop(0),
                        "HiddenSizes").ravel()
            if np.any(hv != np.round(hv)) or np.any(hv < 1):
                err("fitnet: HiddenSizes بردار عددهای صحیح مثبت "
                    "است")
            hidden = [int(v) for v in hv]
        opts = name_value(
            "fitnet", rest,
            ["HiddenSizes", "Activation", "TrainFcn", "Epochs",
             "LearnRate", "BatchSize", "ValidationFraction",
             "Patience", "WeightDecay", "Seed"])
        if "HiddenSizes" in opts:
            hv = matrix("fitnet", opts["HiddenSizes"],
                        "HiddenSizes").ravel()
            if np.any(hv != np.round(hv)) or np.any(hv < 1):
                err("fitnet: HiddenSizes بردار عددهای صحیح مثبت "
                    "است")
            hidden = [int(v) for v in hv]
        act = "tanh"
        if "Activation" in opts:
            t = text_of(opts["Activation"])
            if t is None or t.strip().lower() not in (
                    "tanh", "relu", "sigmoid"):
                err("fitnet: Activation یکی از tanh، relu و "
                    "sigmoid است")
            act = t.strip().lower()
        train_fcn = "adam"
        if "TrainFcn" in opts:
            t = text_of(opts["TrainFcn"])
            if t is None or t.strip().lower() not in (
                    "adam", "sgd"):
                err("fitnet: TrainFcn یا 'adam' است یا 'sgd'")
            train_fcn = t.strip().lower()
        epochs = 500
        if "Epochs" in opts:
            try:
                v = float(scalar(opts["Epochs"]))
            except EvalError:
                err("fitnet: Epochs عدد صحیح مثبت است")
            if v != int(v) or v < 1:
                err("fitnet: Epochs عدد صحیح مثبت است")
            epochs = int(v)
        learn_rate = 0.01 if train_fcn == "adam" else 0.05
        if "LearnRate" in opts:
            try:
                learn_rate = float(scalar(opts["LearnRate"]))
            except EvalError:
                err("fitnet: LearnRate عدد مثبت است")
            if not learn_rate > 0:
                err("fitnet: LearnRate عدد مثبت است")
        batch = min(32, n)
        if "BatchSize" in opts:
            try:
                v = float(scalar(opts["BatchSize"]))
            except EvalError:
                err("fitnet: BatchSize عدد صحیح مثبت است")
            if v != int(v) or v < 1:
                err("fitnet: BatchSize عدد صحیح مثبت است")
            batch = min(int(v), n)
        val_frac = 0.15
        if "ValidationFraction" in opts:
            try:
                val_frac = float(scalar(
                    opts["ValidationFraction"]))
            except EvalError:
                err("fitnet: ValidationFraction میان 0 و 1 است")
            if not 0.0 <= val_frac < 1.0:
                err("fitnet: ValidationFraction میان 0 و 1 است")
        patience = 30
        if "Patience" in opts:
            try:
                v = float(scalar(opts["Patience"]))
            except EvalError:
                err("fitnet: Patience عدد صحیح مثبت است")
            if v != int(v) or v < 1:
                err("fitnet: Patience عدد صحیح مثبت است")
            patience = int(v)
        weight_decay = 1e-4
        if "WeightDecay" in opts:
            try:
                weight_decay = float(scalar(opts["WeightDecay"]))
            except EvalError:
                err("fitnet: WeightDecay عدد نامنفی است")
            if weight_decay < 0:
                err("fitnet: WeightDecay عدد نامنفی است")
        seed = 0
        if "Seed" in opts:
            try:
                v = float(scalar(opts["Seed"]))
            except EvalError:
                err("fitnet: Seed عدد صحیح نامنفی است")
            if v != int(v) or v < 0:
                err("fitnet: Seed عدد صحیح نامنفی است")
            seed = int(v)
        rng = np.random.default_rng(seed)
        mu = X.mean(axis=0)
        sigma = X.std(axis=0, ddof=1) if n > 1 else np.ones(p)
        if np.any(sigma == 0):
            err("fitnet: ستون ثابت معنا ندارد؛ حذفش کن")
        Xs = (X - mu) / sigma
        y_mu = y.mean(axis=0)
        y_sigma = y.std(axis=0, ddof=1) if n > 1 else np.ones(q)
        y_sigma = np.where(y_sigma == 0, 1.0, y_sigma)
        ys = (y - y_mu) / y_sigma
        # Validation split (seeded); disabled for tiny data.
        if val_frac > 0 and n >= 10:
            order = rng.permutation(n)
            n_val = max(1, int(round(val_frac * n)))
            val_idx, train_idx = order[:n_val], order[n_val:]
        else:
            val_idx = np.array([], dtype=int)
            train_idx = np.arange(n)
        sizes = [p] + hidden + [q]
        weights, biases = [], []
        for li in range(len(sizes) - 1):
            fan_in, fan_out = sizes[li], sizes[li + 1]
            scale = np.sqrt(2.0 / fan_in) if act == "relu" \
                else np.sqrt(2.0 / (fan_in + fan_out))
            weights.append(rng.normal(
                0, scale, size=(fan_in, fan_out)))
            biases.append(np.zeros(fan_out))
        # Optimiser state.
        m_w = [np.zeros_like(w) for w in weights]
        v_w = [np.zeros_like(w) for w in weights]
        m_b = [np.zeros_like(b) for b in biases]
        v_b = [np.zeros_like(b) for b in biases]
        vel_w = [np.zeros_like(w) for w in weights]
        vel_b = [np.zeros_like(b) for b in biases]
        step = 0

        def mse_original(idx):
            out, _ = forward(weights, biases, Xs[idx], act)
            pred = out * y_sigma + y_mu
            return float(np.mean((pred - y[idx]) ** 2))

        best_val = np.inf
        best_snapshot = None
        best_epoch = 0
        wait = 0
        loss_history, val_history = [], []
        epochs_run = 0
        for epoch in range(1, epochs + 1):
            epochs_run = epoch
            order = train_idx[rng.permutation(len(train_idx))]
            for start in range(0, len(order), batch):
                idx = order[start:start + batch]
                out, acts = forward(weights, biases, Xs[idx], act)
                m = len(idx)
                delta = 2.0 * (out - ys[idx]) / (m * q)
                grads_w = [None] * len(weights)
                grads_b = [None] * len(biases)
                for li in reversed(range(len(weights))):
                    grads_w[li] = acts[li].T @ delta \
                        + weight_decay * weights[li]
                    grads_b[li] = delta.sum(axis=0)
                    if li > 0:
                        delta = (delta @ weights[li].T) \
                            * activate_grad(acts[li], act)
                step += 1
                if train_fcn == "adam":
                    b1, b2, eps = 0.9, 0.999, 1e-8
                    for li in range(len(weights)):
                        m_w[li] = b1 * m_w[li] \
                            + (1 - b1) * grads_w[li]
                        v_w[li] = b2 * v_w[li] \
                            + (1 - b2) * grads_w[li] ** 2
                        m_b[li] = b1 * m_b[li] \
                            + (1 - b1) * grads_b[li]
                        v_b[li] = b2 * v_b[li] \
                            + (1 - b2) * grads_b[li] ** 2
                        mh = m_w[li] / (1 - b1 ** step)
                        vh = v_w[li] / (1 - b2 ** step)
                        weights[li] -= learn_rate * mh \
                            / (np.sqrt(vh) + eps)
                        mh = m_b[li] / (1 - b1 ** step)
                        vh = v_b[li] / (1 - b2 ** step)
                        biases[li] -= learn_rate * mh \
                            / (np.sqrt(vh) + eps)
                else:
                    momentum = 0.9
                    for li in range(len(weights)):
                        vel_w[li] = momentum * vel_w[li] \
                            - learn_rate * grads_w[li]
                        vel_b[li] = momentum * vel_b[li] \
                            - learn_rate * grads_b[li]
                        weights[li] += vel_w[li]
                        biases[li] += vel_b[li]
            loss_history.append(mse_original(train_idx))
            if len(val_idx):
                val_mse = mse_original(val_idx)
                val_history.append(val_mse)
                if val_mse < best_val - 1e-12:
                    best_val = val_mse
                    best_epoch = epoch
                    best_snapshot = (
                        [w.copy() for w in weights],
                        [b.copy() for b in biases])
                    wait = 0
                else:
                    wait += 1
                    if wait >= patience:
                        break
        if best_snapshot is not None:
            weights, biases = best_snapshot
        else:
            best_epoch = epochs_run
            best_val = float("nan")
        train_mse = mse_original(train_idx)
        fields = {
            "ModelType": "fitnet",
            "Weights": CellArray([[w] for w in weights]),
            "Biases": CellArray([[b.reshape(1, -1)]
                                 for b in biases]),
            "HiddenSizes": np.array(hidden, dtype=float)
                .reshape(1, -1),
            "Activation": act,
            "Mu": mu.reshape(1, -1),
            "Sigma": sigma.reshape(1, -1),
            "YMu": y_mu.reshape(1, -1),
            "YSigma": y_sigma.reshape(1, -1),
            "TrainingMSE": num(train_mse),
            "ValidationMSE": num(best_val),
            "BestEpoch": num(best_epoch),
            "EpochsRun": num(epochs_run),
            "LossHistory": np.array(loss_history).reshape(-1, 1),
            "ValLossHistory": np.array(val_history).reshape(-1, 1)
                if val_history else np.zeros((0, 1)),
            "NumObservations": num(n),
            "NumPredictors": num(p),
            "NumOutputs": num(q),
        }
        return StructArray(list(fields), [[fields]])

    def predict_net(it, a):
        if len(a) != 2:
            err("predictNet دو ورودی می‌خواهد: "
                "yhat = predictNet(net, Xnew)")
        d = get_model("predictNet", a[0], "fitnet")
        p = int(float(np.asarray(d["NumPredictors"]).ravel()[0]))
        Xnew = matrix("predictNet", a[1], "Xnew")
        if Xnew.shape[1] != p:
            if Xnew.size == p:
                Xnew = Xnew.reshape(1, p)
            elif p == 1 and Xnew.shape[0] == 1:
                Xnew = Xnew.reshape(-1, 1)
            else:
                err("predictNet: شمار ستون‌های Xnew با مدل "
                    "نمی‌خواند")
        mu = np.asarray(d["Mu"], dtype=float).ravel()
        sigma = np.asarray(d["Sigma"], dtype=float).ravel()
        Xs = (Xnew - mu) / sigma
        weights = [np.asarray(row[0], dtype=float)
                   for row in d["Weights"].data]
        biases = [np.asarray(row[0], dtype=float).ravel()
                  for row in d["Biases"].data]
        out, _ = forward(weights, biases, Xs, d["Activation"])
        y_mu = np.asarray(d["YMu"], dtype=float).ravel()
        y_sigma = np.asarray(d["YSigma"], dtype=float).ravel()
        return out * y_sigma + y_mu

    cat = "یادگیری ماشین"
    return {
        "fitnet": (fitnet,
                   "net = fitnet(X, y, [10 5], 'Epochs', 500)\n"
                   "شبکهٔ عصبی MLP رگرسیونی با پس‌انتشار: "
                   "HiddenSizes بردار لایه‌های پنهان (پیش‌فرض "
                   "[10])، Activation یکی از tanh (پیش‌فرض)، relu "
                   "و sigmoid، TrainFcn یا 'adam' (پیش‌فرض) یا "
                   "'sgd' با تکانه است. ورودی و هدف استاندارد "
                   "می‌شوند؛ ValidationFraction (پیش‌فرض 0.15) و "
                   "Patience توقف زودهنگام با بازگرداندن بهترین "
                   "وزن‌ها را می‌دهند. گزینه‌ها: LearnRate، "
                   "BatchSize، WeightDecay، Seed (تکرارپذیر). "
                   "مدل Weights و Biases و TrainingMSE و "
                   "ValidationMSE و BestEpoch و LossHistory "
                   "دارد؛ پیش‌بینی با predictNet است.\n"
                   "مثال: net = fitnet((0:0.5:5)', sin(0:0.5:5)', "
                   "[8], 'Epochs', 300); yhat = predictNet(net, "
                   "1.5)",
                   (-1, 1), cat),
        "predictNet": (predict_net,
                       "yhat = predictNet(net, Xnew)\n"
                       "پیش‌بینی مدل fitnet برای هر سطر Xnew.\n"
                       "مثال: net = fitnet((0:0.5:5)', "
                       "sin(0:0.5:5)', [8], 'Epochs', 200); "
                       "yhat = predictNet(net, 1.5)",
                       (2, 1), cat),
    }
