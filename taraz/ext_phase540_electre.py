"""Phase 540: ELECTRE I outranking and kernel (electre).

Concordance C(a,b) is the total weight of criteria where a is at
least as good as b; discordance D(a,b) is the largest range-scaled
shortfall of a against b.  a outranks b when C >= cThreshold and
D <= dThreshold.  The kernel holds alternatives outranked by none.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def inputs(a):
        if len(a) not in (3, 5):
            raise EvalError(
                "electre سه یا پنج ورودی می‌خواهد: [kernel, info] = "
                "electre(X, weights, types [, cThreshold, dThreshold])")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError("electre: X باید ماتریس عددی حقیقی باشد")
        X = np.asarray(arr, dtype=float)
        if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] == 0:
            raise EvalError("electre: X دست‌کم دو گزینه (سطر) و یک "
                            "معیار (ستون) دارد")
        if not np.all(np.isfinite(X)):
            raise EvalError("electre: X نباید نامتناهی باشد")
        warr = as_array(a[1])
        if not isinstance(warr, np.ndarray) or np.iscomplexobj(warr):
            raise EvalError("electre: weights باید بردار عددی حقیقی باشد")
        w = np.asarray(warr, dtype=float)
        if w.size == 0 or min(w.shape) != 1:
            raise EvalError("electre: weights بردار ناتهی است")
        w = w.ravel()
        if len(w) != X.shape[1]:
            raise EvalError("electre: weights برای هر معیار یک وزن دارد")
        if np.any(w < 0) or np.sum(w) <= 0 \
                or not np.all(np.isfinite(w)):
            raise EvalError("electre: وزن‌ها نامنفی با مجموع مثبت‌اند")
        w = w / np.sum(w)
        text = H["text_of"](a[2])
        if text is not None:
            chars = text.strip().lower().replace(" ", "")
            if len(chars) != X.shape[1] or any(c not in "bc"
                                               for c in chars):
                raise EvalError("electre: types رشته‌ای از b (سود) و "
                                "c (هزینه) یا بردار 1 و ‎-1‎ است")
            types = np.array([1.0 if c == "b" else -1.0 for c in chars])
        else:
            tarr = as_array(a[2])
            if not isinstance(tarr, np.ndarray) or np.iscomplexobj(tarr):
                raise EvalError("electre: types بردار 1 (سود) و ‎-1‎ "
                                "(هزینه) یا رشتهٔ b/c است")
            types = np.asarray(tarr, dtype=float)
            if types.size == 0 or min(types.shape) != 1:
                raise EvalError("electre: types بردار ناتهی است")
            types = types.ravel()
            if len(types) != X.shape[1] \
                    or np.any(~np.isin(types, [1.0, -1.0])):
                raise EvalError("electre: types برای هر معیار 1 (سود) "
                                "یا ‎-1‎ (هزینه) است")
        thresholds = [0.7, 0.3]
        for k in range(2):
            if len(a) == 5:
                tarr = as_array(a[3 + k])
                if not isinstance(tarr, np.ndarray) or tarr.size != 1:
                    raise EvalError("electre: آستانه‌ها اسکالرند")
                thresholds[k] = float(
                    np.asarray(tarr, dtype=float).ravel()[0])
                if not 0 <= thresholds[k] <= 1:
                    raise EvalError("electre: آستانهٔ هماهنگی و ناهماهنگی "
                                    "میان 0 و 1 است")
        return X, w, types, thresholds[0], thresholds[1]

    def electre(it, a):
        X, w, types, c_thr, d_thr = inputs(a)
        m = X.shape[0]
        # Orient every criterion so larger is better.
        Y = X * types
        ranges = np.max(Y, axis=0) - np.min(Y, axis=0)
        ranges = np.where(ranges == 0, 1.0, ranges)
        concordance = np.eye(m)
        discordance = np.zeros((m, m))
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                diff = Y[i] - Y[j]
                concordance[i, j] = np.sum(w[diff >= 0])
                shortfall = np.maximum(-diff, 0) / ranges
                discordance[i, j] = np.max(shortfall)
        outranking = (concordance >= c_thr) & (discordance <= d_thr)
        np.fill_diagonal(outranking, False)
        kernel = np.where(~np.any(outranking, axis=0))[0] + 1
        net = np.sum(outranking, axis=1) - np.sum(outranking, axis=0)
        fields = ["concordance", "discordance", "outranking",
                  "netOutranking", "cThreshold", "dThreshold", "weights"]
        row = {
            "concordance": concordance,
            "discordance": discordance,
            "outranking": outranking,
            "netOutranking": net.astype(float).reshape(-1, 1),
            "cThreshold": np.array([[c_thr]]),
            "dThreshold": np.array([[d_thr]]),
            "weights": w.reshape(1, -1),
        }
        return multi_out(it, [kernel.astype(float).reshape(1, -1),
                              StructArray(fields, [[row]])])

    return {"electre": (
        electre,
        "[kernel, info] = electre(X, weights, types "
        "[, cThreshold, dThreshold])\n"
        "الکتر یک: سطرهای X گزینه و ستون‌ها معیارند؛ types سود 1 و "
        "هزینه ‎-1‎ یا رشتهٔ b/c است. هماهنگی C(a,b) مجموع وزن "
        "معیارهایی است که a در آن‌ها دست‌کم به خوبی b است و ناهماهنگی "
        "D(a,b) بزرگ‌ترین کاستی a از b مقیاس‌شده با دامنهٔ معیار؛ a "
        "بر b چیره است اگر C دست‌کم cThreshold (پیش‌فرض 0.7) و D "
        "حداکثر dThreshold (پیش‌فرض 0.3) باشد. kernel گزینه‌هایی "
        "است که هیچ گزینه‌ای بر آن‌ها چیره نیست؛ info ماتریس‌های "
        "هماهنگی و ناهماهنگی و چیرگی و امتیاز خالص چیرگی را دارد.\n"
        "مثال: [kernel, info] = electre([10 0; 9 9; 0 10], "
        "[0.6 0.4], [1 1], 0.6, 0.5)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
