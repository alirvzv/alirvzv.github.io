"""Phase 356: fitrtree - CART regression tree.

Variance-reduction splits, MinLeafSize / MinParentSize /
MaxNumSplits, cost-complexity (weakest-link) pruning with Alpha,
impurity-based predictor importance.  predictRTree is the
companion predictor (CutVar, not CutPredictor, so the core
predict never misdispatches this model as a classification tree).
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

    def get_model(name, v, typ):
        if not isinstance(v, StructArray) or v.size != 1 \
                or "ModelType" not in v.fields \
                or v.data[0][0].get("ModelType") != typ:
            err(f"{name}: ورودی نخست مدل {typ} است")
        return v.data[0][0]

    def fitrtree(it, a):
        if len(a) < 2:
            err("fitrtree دو ورودی می‌خواهد: "
                "mdl = fitrtree(X, y)")
        X = matrix("fitrtree", a[0])
        n, p = X.shape
        ya = matrix("fitrtree", a[1], "y")
        y = ya.ravel(order="F") if ya.shape[1] == 1 else ya.ravel()
        if y.size != n:
            err("fitrtree: y به درازای شمار سطرهای X باشد")
        opts = name_value(
            "fitrtree", list(a[2:]),
            ["MaxNumSplits", "MinLeafSize", "MinParentSize",
             "Alpha"])
        max_splits = max(0, n - 1)
        if "MaxNumSplits" in opts:
            try:
                v = float(scalar(opts["MaxNumSplits"]))
            except EvalError:
                err("fitrtree: MaxNumSplits عدد صحیح نامنفی است")
            if v != int(v) or v < 0:
                err("fitrtree: MaxNumSplits عدد صحیح نامنفی است")
            max_splits = int(v)
        min_leaf = 1
        if "MinLeafSize" in opts:
            try:
                v = float(scalar(opts["MinLeafSize"]))
            except EvalError:
                err("fitrtree: MinLeafSize عدد صحیح مثبت است")
            if v != int(v) or v < 1:
                err("fitrtree: MinLeafSize عدد صحیح مثبت است")
            min_leaf = int(v)
        min_parent = 10
        if "MinParentSize" in opts:
            try:
                v = float(scalar(opts["MinParentSize"]))
            except EvalError:
                err("fitrtree: MinParentSize عدد صحیح دست‌کم 2 "
                    "است")
            if v != int(v) or v < 2:
                err("fitrtree: MinParentSize عدد صحیح دست‌کم 2 "
                    "است")
            min_parent = int(v)
        alpha = 0.0
        if "Alpha" in opts:
            try:
                alpha = float(scalar(opts["Alpha"]))
            except EvalError:
                err("fitrtree: Alpha عدد نامنفی است")
            if alpha < 0:
                err("fitrtree: Alpha عدد نامنفی است")

        splits_used = [0]

        def build(rows):
            node = {"rows": rows, "mean": float(y[rows].mean()),
                    "sse": float(np.sum(
                        (y[rows] - y[rows].mean()) ** 2)),
                    "cut_var": 0, "cut": float("nan"),
                    "left": None, "right": None, "gain": 0.0}
            if len(rows) < min_parent or node["sse"] <= 0 \
                    or splits_used[0] >= max_splits:
                return node
            best = None
            total = y[rows].sum()
            total_sq = np.sum(y[rows] ** 2)
            for j in range(p):
                order = rows[np.argsort(X[rows, j], kind="stable")]
                vals = X[order, j]
                ys = y[order]
                csum = np.cumsum(ys)
                csq = np.cumsum(ys ** 2)
                for t in range(len(order) - 1):
                    if vals[t] == vals[t + 1]:
                        continue
                    nl, nr = t + 1, len(order) - t - 1
                    if nl < min_leaf or nr < min_leaf:
                        continue
                    sse_l = csq[t] - csum[t] ** 2 / nl
                    sse_r = (total_sq - csq[t]) \
                        - (total - csum[t]) ** 2 / nr
                    sse = sse_l + sse_r
                    if best is None or sse < best[0] - 1e-12:
                        best = (sse, j,
                                0.5 * (vals[t] + vals[t + 1]))
            if best is None or best[0] >= node["sse"] - 1e-12:
                return node
            splits_used[0] += 1
            node["cut_var"] = best[1] + 1
            node["cut"] = float(best[2])
            node["gain"] = node["sse"] - best[0]
            mask = X[rows, best[1]] < best[2]
            node["left"] = build(rows[mask])
            node["right"] = build(rows[~mask])
            return node

        root = build(np.arange(n))

        def leaf_sse(node):
            if node["left"] is None:
                return node["sse"], 1
            ls, lc = leaf_sse(node["left"])
            rs, rc = leaf_sse(node["right"])
            return ls + rs, lc + rc

        def prune(node):
            """Weakest-link: collapse internal nodes whose
            cost-complexity g(t) <= Alpha (MSE units)."""
            while True:
                weakest = [None, np.inf]

                def visit(nd):
                    if nd["left"] is None:
                        return
                    sub_sse, leaves = leaf_sse(nd)
                    if leaves > 1:
                        g = (nd["sse"] - sub_sse) \
                            / (leaves - 1) / n
                        if g < weakest[1]:
                            weakest[0], weakest[1] = nd, g
                    visit(nd["left"])
                    visit(nd["right"])

                visit(node)
                if weakest[0] is None or weakest[1] > alpha:
                    return
                nd = weakest[0]
                nd["left"] = nd["right"] = None
                nd["cut_var"] = 0
                nd["cut"] = float("nan")
                nd["gain"] = 0.0

        if alpha > 0:
            prune(root)
        # Flatten (preorder); importance from retained splits.
        flat = []

        def flatten(node):
            idx = len(flat)
            flat.append(node)
            node["flat_idx"] = idx
            if node["left"] is not None:
                flatten(node["left"])
                flatten(node["right"])

        flatten(root)
        children = np.zeros((len(flat), 2))
        importance = np.zeros(p)
        for node in flat:
            if node["left"] is not None:
                children[node["flat_idx"]] = [
                    node["left"]["flat_idx"] + 1,
                    node["right"]["flat_idx"] + 1]
                importance[node["cut_var"] - 1] += node["gain"]
        if importance.sum() > 0:
            importance = importance / importance.sum()
        leaf_total, leaf_count = leaf_sse(root)
        mse = leaf_total / n
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - leaf_total / ss_tot if ss_tot > 0 \
            else float("nan")
        fields = {
            "ModelType": "fitrtree",
            "Children": children,
            "CutVar": np.array([nd["cut_var"] for nd in flat],
                               dtype=float).reshape(-1, 1),
            "CutPoint": np.array([nd["cut"] for nd in flat])
                .reshape(-1, 1),
            "IsBranchNode": np.array(
                [nd["left"] is not None for nd in flat])
                .reshape(-1, 1),
            "NodeMean": np.array([nd["mean"] for nd in flat])
                .reshape(-1, 1),
            "NodeSize": np.array([len(nd["rows"]) for nd in flat],
                                 dtype=float).reshape(-1, 1),
            "PredictorImportance": importance.reshape(1, -1),
            "NumLeaves": num(leaf_count),
            "TrainingMSE": num(mse),
            "RSquared": num(r2),
            "Alpha": num(alpha),
            "NumObservations": num(n),
            "NumPredictors": num(p),
        }
        return StructArray(list(fields), [[fields]])

    def predict_rtree(it, a):
        if len(a) != 2:
            err("predictRTree دو ورودی می‌خواهد: "
                "yhat = predictRTree(mdl, Xnew)")
        d = get_model("predictRTree", a[0], "fitrtree")
        p = int(float(np.asarray(d["NumPredictors"]).ravel()[0]))
        Xnew = matrix("predictRTree", a[1], "Xnew")
        if Xnew.shape[1] != p:
            if Xnew.size == p:
                Xnew = Xnew.reshape(1, p)
            elif p == 1 and Xnew.shape[0] == 1:
                Xnew = Xnew.reshape(-1, 1)
            else:
                err("predictRTree: شمار ستون‌های Xnew با مدل "
                    "نمی‌خواند")
        children = np.asarray(d["Children"], dtype=float).astype(int)
        cut_var = np.asarray(d["CutVar"], dtype=float).ravel() \
            .astype(int)
        cut_point = np.asarray(d["CutPoint"], dtype=float).ravel()
        node_mean = np.asarray(d["NodeMean"], dtype=float).ravel()
        yhat = np.zeros(Xnew.shape[0])
        for r in range(Xnew.shape[0]):
            node = 0
            while cut_var[node] > 0:
                j = cut_var[node] - 1
                node = children[node, 0] - 1 \
                    if Xnew[r, j] < cut_point[node] \
                    else children[node, 1] - 1
            yhat[r] = node_mean[node]
        return yhat.reshape(-1, 1)

    cat = "یادگیری ماشین"
    return {
        "fitrtree": (fitrtree,
                     "mdl = fitrtree(X, y, 'MinLeafSize', 5)\n"
                     "درخت رگرسیون CART با برش‌های کاهندهٔ واریانس: "
                     "MaxNumSplits، MinLeafSize (پیش‌فرض 1)، "
                     "MinParentSize (پیش‌فرض 10) و Alpha هرس "
                     "هزینه-پیچیدگی (ضعیف‌ترین حلقه؛ Alpha بزرگ "
                     "درخت را تا ریشه می‌هرسد). مدل NodeMean و "
                     "CutVar و CutPoint و PredictorImportance و "
                     "TrainingMSE و RSquared و NumLeaves دارد؛ "
                     "پیش‌بینی با predictRTree است.\n"
                     "مثال: mdl = fitrtree((1:10)', "
                     "[0;0;0;0;0;10;10;10;10;10]); yhat = "
                     "predictRTree(mdl, 7)",
                     (-1, 1), cat),
        "predictRTree": (predict_rtree,
                         "yhat = predictRTree(mdl, Xnew)\n"
                         "پیش‌بینی مدل fitrtree: میانگین برگ هر "
                         "سطر Xnew.\n"
                         "مثال: mdl = fitrtree((1:10)', "
                         "[0;0;0;0;0;10;10;10;10;10]); yhat = "
                         "predictRTree(mdl, 3)",
                         (2, 1), cat),
    }
