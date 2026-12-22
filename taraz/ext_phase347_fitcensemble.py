"""Phase 347: fitcensemble - bagged trees (random forest) and
AdaBoost (SAMME) over weighted CART classification trees.

Trees are stored flattened (TreeChildren/CutVar/CutPoint/
NodeProbability with TreeRoots offsets) so the model is a plain
struct.  Bagging reports the out-of-bag error and impurity-based
predictor importance; boosting reports per-tree weights (alpha).
predictEnsemble is the companion predictor.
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
    StringArray = H["StringArray"]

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

    def labels(name, v, n):
        if isinstance(v, (CellArray, StringArray)):
            flat = [x for row in v.data for x in row]
            if len(flat) != n or not all(
                    isinstance(x, str) for x in flat):
                err(f"{name}: برچسب‌ها به درازای شمار سطرهای X "
                    "باشند")
            classes = sorted(set(flat))
            kind = "string" if isinstance(v, StringArray) else "cell"
            return classes, np.array(
                [classes.index(x) for x in flat]), kind
        if text_of(v) is not None:
            err(f"{name}: برچسب‌ها بردار عددی یا سلول رشته‌ها هستند")
        a = matrix(name, v, "y")
        flat = a.ravel(order="F") if a.shape[1] == 1 else a.ravel()
        if flat.size != n:
            err(f"{name}: برچسب‌ها به درازای شمار سطرهای X باشند")
        classes = sorted(set(float(x) for x in flat))
        return classes, np.array(
            [classes.index(float(x)) for x in flat]), "numeric"

    def fmt_labels(codes, classes, kind):
        codes = np.asarray(codes, dtype=int).ravel()
        if kind == "numeric":
            return np.array([classes[c] for c in codes],
                            dtype=float).reshape(-1, 1)
        if kind == "string":
            return StringArray([[classes[c]] for c in codes])
        return CellArray([[classes[c]] for c in codes])

    def class_names(classes, kind):
        if kind == "numeric":
            return np.array(classes, dtype=float).reshape(-1, 1)
        return CellArray([[c] for c in classes])

    def opt_int(name, opts, key, lo, what):
        try:
            v = float(scalar(opts[key]))
        except EvalError:
            err(f"{name}: {key} {what} است")
        if v != int(v) or v < lo:
            err(f"{name}: {key} {what} است")
        return int(v)

    def get_model(name, v, typ):
        if not isinstance(v, StructArray) or v.size != 1 \
                or "ModelType" not in v.fields \
                or v.data[0][0].get("ModelType") != typ:
            err(f"{name}: ورودی نخست مدل {typ} است")
        return v.data[0][0]

    def model_classes(d):
        kind = d.get("LabelType", "numeric")
        raw = d["ClassNames"]
        if isinstance(raw, CellArray):
            return [row[0] for row in raw.data], kind
        return [float(x) for x in np.asarray(raw).ravel()], kind

    def fitcensemble(it, a):
        if len(a) < 2:
            err("fitcensemble دو ورودی می‌خواهد: "
                "mdl = fitcensemble(X, y)")
        X = matrix("fitcensemble", a[0])
        n, p = X.shape
        classes, codes, kind = labels("fitcensemble", a[1], n)
        k = len(classes)
        if k < 2:
            err("fitcensemble: دست‌کم دو کلاس لازم است")
        opts = name_value(
            "fitcensemble", list(a[2:]),
            ["Method", "NumLearningCycles", "LearnRate",
             "MaxNumSplits", "MinLeafSize", "MinParentSize",
             "NumPredictorsToSample", "Seed"])
        method = "bag"
        if "Method" in opts:
            t = text_of(opts["Method"])
            if t is None or t.strip().lower() not in (
                    "bag", "adaboostm1", "adaboost", "samme"):
                err("fitcensemble: Method یا 'Bag' است یا "
                    "'AdaBoostM1'")
            method = "bag" if t.strip().lower() == "bag" else "boost"
        cycles = 100
        if "NumLearningCycles" in opts:
            cycles = opt_int("fitcensemble", opts,
                             "NumLearningCycles", 1,
                             "عدد صحیح مثبت")
        learn_rate = 1.0
        if "LearnRate" in opts:
            try:
                learn_rate = float(scalar(opts["LearnRate"]))
            except EvalError:
                err("fitcensemble: LearnRate عدد مثبت است")
            if not learn_rate > 0:
                err("fitcensemble: LearnRate عدد مثبت است")
            if method == "bag" and learn_rate != 1.0:
                err("fitcensemble: LearnRate فقط برای بوستینگ است")
        max_splits = max(1, n - 1) if method == "bag" else 10
        if "MaxNumSplits" in opts:
            max_splits = opt_int("fitcensemble", opts,
                                 "MaxNumSplits", 0,
                                 "عدد صحیح نامنفی")
        min_leaf = 1
        if "MinLeafSize" in opts:
            min_leaf = opt_int("fitcensemble", opts, "MinLeafSize",
                               1, "عدد صحیح مثبت")
        min_parent = 2
        if "MinParentSize" in opts:
            min_parent = opt_int("fitcensemble", opts,
                                 "MinParentSize", 2,
                                 "عدد صحیح دست‌کم 2")
        if "NumPredictorsToSample" in opts:
            v = opts["NumPredictorsToSample"]
            t = text_of(v)
            if t is not None:
                if t.strip().lower() != "all":
                    err("fitcensemble: NumPredictorsToSample یا "
                        "عدد صحیح است یا 'all'")
                mtry = p
            else:
                mtry = opt_int("fitcensemble", opts,
                               "NumPredictorsToSample", 1,
                               "عدد صحیح مثبت")
                if mtry > p:
                    err("fitcensemble: NumPredictorsToSample از "
                        "شمار ستون‌ها بیشتر نیست")
        else:
            mtry = max(1, int(np.ceil(np.sqrt(p)))) \
                if method == "bag" else p
        seed = 0
        if "Seed" in opts:
            seed = opt_int("fitcensemble", opts, "Seed", 0,
                           "عدد صحیح نامنفی")
        rng = np.random.default_rng(seed)

        def gini(wcounts):
            tot = wcounts.sum()
            if tot <= 0:
                return 0.0
            pr = wcounts / tot
            return float(1.0 - np.sum(pr ** 2))

        importance = np.zeros(p)

        def build_tree(rows, wts):
            """Weighted CART; rows/wts aligned. Returns node list."""
            nodes = []
            splits_used = [0]

            def best_split(rws, ws):
                total_w = ws.sum()
                counts = np.zeros(k)
                np.add.at(counts, codes[rws], ws)
                base = gini(counts)
                if base <= 0:
                    return None
                feats = np.arange(p) if mtry >= p else \
                    np.sort(rng.choice(p, size=mtry, replace=False))
                best = None
                for j in feats:
                    order = np.argsort(X[rws, j], kind="stable")
                    orows, ows = rws[order], ws[order]
                    vals = X[orows, j]
                    left = np.zeros(k)
                    wl = 0.0
                    for t in range(len(orows) - 1):
                        left[codes[orows[t]]] += ows[t]
                        wl += ows[t]
                        if vals[t] == vals[t + 1]:
                            continue
                        nl, nr = t + 1, len(orows) - t - 1
                        if nl < min_leaf or nr < min_leaf:
                            continue
                        wr = total_w - wl
                        score = (wl * gini(left)
                                 + wr * gini(counts - left)) / total_w
                        if best is None or score < best[0] - 1e-15:
                            best = (score, int(j),
                                    0.5 * (vals[t] + vals[t + 1]),
                                    base)
                # Zero-gain splits are allowed (XOR needs one);
                # MaxNumSplits and MinLeafSize bound the growth.
                if best is None or best[0] > base + 1e-12:
                    return None
                return best

            def build(rws, ws):
                counts = np.zeros(k)
                np.add.at(counts, codes[rws], ws)
                node = {"cut_var": 0, "cut": float("nan"),
                         "left": 0, "right": 0,
                         "prob": counts / counts.sum(),
                         "size": len(rws)}
                nodes.append(node)
                idx = len(nodes) - 1
                if len(rws) >= min_parent \
                        and np.count_nonzero(counts) > 1 \
                        and splits_used[0] < max_splits:
                    split = best_split(rws, ws)
                    if split is not None:
                        score, j, cut, base = split
                        importance[j] += (ws.sum() / w_total[0]) \
                            * (base - score)
                        splits_used[0] += 1
                        node["cut_var"] = j + 1
                        node["cut"] = float(cut)
                        mask = X[rws, j] < cut
                        node["left"] = build(rws[mask],
                                             ws[mask]) + 1
                        node["right"] = build(rws[~mask],
                                              ws[~mask]) + 1
                return idx

            w_total = [float(wts.sum())]
            build(rows, wts)
            return nodes

        def tree_predict(nodes, Xq):
            prob = np.zeros((Xq.shape[0], k))
            for r in range(Xq.shape[0]):
                node = nodes[0]
                while node["cut_var"] > 0:
                    j = node["cut_var"] - 1
                    nxt = node["left"] if Xq[r, j] < node["cut"] \
                        else node["right"]
                    node = nodes[nxt - 1]
                prob[r] = node["prob"]
            return prob

        all_trees, tree_weights = [], []
        oob_votes = np.zeros((n, k))
        oob_count = np.zeros(n)
        if method == "bag":
            for _ in range(cycles):
                rows = rng.integers(0, n, size=n)
                nodes = build_tree(rows, np.ones(n))
                all_trees.append(nodes)
                tree_weights.append(1.0)
                inbag = np.zeros(n, dtype=bool)
                inbag[np.unique(rows)] = True
                if np.any(~inbag):
                    oob_votes[~inbag] += tree_predict(
                        nodes, X[~inbag])
                    oob_count[~inbag] += 1
        else:
            w = np.full(n, 1.0 / n)
            for _ in range(cycles):
                nodes = build_tree(np.arange(n), w * n)
                prob = tree_predict(nodes, X)
                pred = np.argmax(prob, axis=1)
                miss = pred != codes
                err_w = float(np.sum(w[miss]))
                if err_w >= 1.0 - 1.0 / k:
                    if not all_trees:
                        err("fitcensemble: نخستین درخت بوستینگ از "
                            "حدس تصادفی بدتر است؛ MaxNumSplits را "
                            "بیشتر کن")
                    break
                err_c = min(max(err_w, 1e-12), 1.0 - 1e-12)
                alpha = learn_rate * (np.log((1.0 - err_c) / err_c)
                                      + np.log(k - 1))
                all_trees.append(nodes)
                tree_weights.append(float(alpha))
                if err_w <= 1e-12:
                    break
                w = w * np.exp(alpha * miss)
                w /= w.sum()
        if not all_trees:
            err("fitcensemble: هیچ درختی ساخته نشد")
        # Flatten trees with global child indices.
        children, cut_var, cut_point, node_prob, node_size = \
            [], [], [], [], []
        roots = []
        for nodes in all_trees:
            offset = len(children)
            roots.append(offset + 1)
            for nd in nodes:
                children.append([
                    nd["left"] + offset if nd["left"] else 0,
                    nd["right"] + offset if nd["right"] else 0])
                cut_var.append(nd["cut_var"])
                cut_point.append(nd["cut"])
                node_prob.append(nd["prob"])
                node_size.append(nd["size"])
        if importance.sum() > 0:
            importance = importance / importance.sum()
        # Training (resubstitution) error via the ensemble vote.
        score = np.zeros((n, k))
        for nodes, tw in zip(all_trees, tree_weights):
            prob = tree_predict(nodes, X)
            if method == "bag":
                score += tw * prob
            else:
                onehot = np.zeros((n, k))
                onehot[np.arange(n), np.argmax(prob, axis=1)] = 1.0
                score += tw * onehot
        train_err = float(np.mean(np.argmax(score, axis=1) != codes))
        if method == "bag" and np.any(oob_count > 0):
            has = oob_count > 0
            oob_err = float(np.mean(
                np.argmax(oob_votes[has], axis=1) != codes[has]))
        else:
            oob_err = float("nan")
        fields = {
            "ModelType": "fitcensemble",
            "Method": "Bag" if method == "bag" else "AdaBoostM1",
            "ClassNames": class_names(classes, kind),
            "LabelType": kind,
            "NumTrees": num(len(all_trees)),
            "TreeWeights": np.array(tree_weights).reshape(-1, 1),
            "TreeRoots": np.array(roots, dtype=float).reshape(-1, 1),
            "TreeChildren": np.array(children, dtype=float),
            "CutVar": np.array(cut_var, dtype=float).reshape(-1, 1),
            "CutPoint": np.array(cut_point).reshape(-1, 1),
            "NodeProbability": np.array(node_prob),
            "NodeSize": np.array(node_size, dtype=float).reshape(-1, 1),
            "PredictorImportance": importance.reshape(1, -1),
            "OOBError": num(oob_err),
            "ResubstitutionLoss": num(train_err),
            "NumObservations": num(n),
            "NumPredictors": num(p),
        }
        return StructArray(list(fields), [[fields]])

    def predict_ensemble(it, a):
        if len(a) != 2:
            err("predictEnsemble دو ورودی می‌خواهد: "
                "[label, score] = predictEnsemble(mdl, Xnew)")
        d = get_model("predictEnsemble", a[0], "fitcensemble")
        classes, kind = model_classes(d)
        p = int(float(np.asarray(d["NumPredictors"]).ravel()[0]))
        Xnew = matrix("predictEnsemble", a[1], "Xnew")
        if Xnew.shape[1] != p:
            if Xnew.size == p:
                Xnew = Xnew.reshape(1, p)
            elif p == 1 and Xnew.shape[0] == 1:
                Xnew = Xnew.reshape(-1, 1)
            else:
                err("predictEnsemble: شمار ستون‌های Xnew با مدل "
                    "نمی‌خواند")
        children = np.asarray(d["TreeChildren"], dtype=float) \
            .astype(int)
        cut_var = np.asarray(d["CutVar"], dtype=float).ravel() \
            .astype(int)
        cut_point = np.asarray(d["CutPoint"], dtype=float).ravel()
        node_prob = np.asarray(d["NodeProbability"], dtype=float)
        roots = np.asarray(d["TreeRoots"], dtype=float).ravel() \
            .astype(int)
        weights = np.asarray(d["TreeWeights"], dtype=float).ravel()
        k = len(classes)
        score = np.zeros((Xnew.shape[0], k))
        for root, tw in zip(roots, weights):
            for r in range(Xnew.shape[0]):
                node = root - 1
                while cut_var[node] > 0:
                    j = cut_var[node] - 1
                    node = children[node, 0] - 1 \
                        if Xnew[r, j] < cut_point[node] \
                        else children[node, 1] - 1
                if d["Method"] == "Bag":
                    score[r] += tw * node_prob[node]
                else:
                    score[r, int(np.argmax(node_prob[node]))] += tw
        total = score.sum(axis=1, keepdims=True)
        score = score / np.where(total == 0, 1.0, total)
        pred = np.argmax(score, axis=1)
        return multi_out(it, [fmt_labels(pred, classes, kind), score])

    cat = "یادگیری ماشین"
    return {
        "fitcensemble": (fitcensemble,
                         "mdl = fitcensemble(X, y, 'Method', 'Bag', "
                         "'NumLearningCycles', 100)\n"
                         "گروه درخت‌های تصمیم: Method یا 'Bag' "
                         "(جنگل تصادفی: بوت‌استرپ و نمونه‌گیری از "
                         "ستون‌ها در هر برش) یا 'AdaBoostM1' "
                         "(بوستینگ SAMME با LearnRate) است. گزینه‌ها: "
                         "NumLearningCycles، MaxNumSplits، "
                         "MinLeafSize، MinParentSize، "
                         "NumPredictorsToSample (یا 'all') و Seed "
                         "(پیش‌فرض 0، تکرارپذیر). مدل "
                         "PredictorImportance و OOBError (فقط Bag) و "
                         "ResubstitutionLoss و TreeWeights دارد؛ "
                         "پیش‌بینی با predictEnsemble است.\n"
                         "مثال: mdl = fitcensemble([0 0;1 0;0 1;9 9;"
                         "8 9;9 8], [1;1;1;2;2;2], "
                         "'NumLearningCycles', 50); label = "
                         "predictEnsemble(mdl, [9 9])",
                         (-1, 1), cat),
        "predictEnsemble": (predict_ensemble,
                            "[label, score] = "
                            "predictEnsemble(mdl, Xnew)\n"
                            "پیش‌بینی مدل fitcensemble: برچسب و "
                            "امتیاز رأی وزن‌دار هر کلاس (سطرها "
                            "جمعشان 1).\n"
                            "مثال: mdl = fitcensemble([0;1;8;9], "
                            "[1;1;2;2], 'NumLearningCycles', 20); "
                            "label = predictEnsemble(mdl, 7)",
                            (2, 2), cat),
    }
