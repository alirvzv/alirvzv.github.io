"""Phase 353: hdbscan - hierarchical density-based clustering.

dbscan was taken by phase 287 during this campaign, so this phase
builds its hierarchical successor HDBSCAN (Campello, Moulavi &
Sander): core distances, mutual-reachability MST, single-linkage
hierarchy, condensed tree with MinClusterSize, and cluster
extraction by stability (excess of mass) or leaf selection.
Noise points are labelled -1; no epsilon has to be chosen, so
clusters of different densities are found together.
"""
import sys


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

    def opt_bool(name, opts, key):
        v = opts[key]
        t = text_of(v)
        if t is not None:
            if t.strip().lower() in ("true", "on", "yes"):
                return True
            if t.strip().lower() in ("false", "off", "no"):
                return False
            err(f"{name}: {key} یا true است یا false")
        try:
            return bool(scalar(v))
        except EvalError:
            err(f"{name}: {key} یا true است یا false")

    def hdbscan(it, a):
        if len(a) < 1:
            err("hdbscan یک ورودی می‌خواهد: idx = hdbscan(X, 5)")
        X = matrix("hdbscan", a[0])
        n, p = X.shape
        if n > 2000:
            err("hdbscan: برای بیش از 2000 مشاهده اجرا نمی‌شود؛ "
                "نمونه بگیر")
        rest = list(a[1:])
        min_cluster = None
        if rest and text_of(rest[0]) is None:
            try:
                v = float(scalar(rest[0]))
            except EvalError:
                err("hdbscan: MinClusterSize عدد صحیح دست‌کم 2 است")
            if v != int(v) or v < 2:
                err("hdbscan: MinClusterSize عدد صحیح دست‌کم 2 است")
            min_cluster = int(v)
            rest.pop(0)
        opts = name_value(
            "hdbscan", rest,
            ["MinClusterSize", "MinSamples", "AllowSingleCluster",
             "ClusterSelectionMethod", "Distance"])
        if "MinClusterSize" in opts:
            if min_cluster is not None:
                err("hdbscan: MinClusterSize یا جایگاهی داده "
                    "می‌شود یا با نام، نه هر دو")
            try:
                v = float(scalar(opts["MinClusterSize"]))
            except EvalError:
                err("hdbscan: MinClusterSize عدد صحیح دست‌کم 2 است")
            if v != int(v) or v < 2:
                err("hdbscan: MinClusterSize عدد صحیح دست‌کم 2 است")
            min_cluster = int(v)
        if min_cluster is None:
            min_cluster = 5
        if min_cluster > n:
            err("hdbscan: MinClusterSize از شمار مشاهده‌ها "
                "بیشتر نیست")
        min_samples = min_cluster
        if "MinSamples" in opts:
            try:
                v = float(scalar(opts["MinSamples"]))
            except EvalError:
                err("hdbscan: MinSamples عدد صحیح مثبت است")
            if v != int(v) or v < 1 or v > n:
                err("hdbscan: MinSamples میان 1 و شمار "
                    "مشاهده‌هاست")
            min_samples = int(v)
        allow_single = False
        if "AllowSingleCluster" in opts:
            allow_single = opt_bool("hdbscan", opts,
                                    "AllowSingleCluster")
        method = "eom"
        if "ClusterSelectionMethod" in opts:
            t = text_of(opts["ClusterSelectionMethod"])
            if t is None or t.strip().lower() not in ("eom", "leaf"):
                err("hdbscan: ClusterSelectionMethod یا 'eom' "
                    "است یا 'leaf'")
            method = t.strip().lower()
        metric = "euclidean"
        if "Distance" in opts:
            t = text_of(opts["Distance"])
            if t is None or t.strip().lower() not in (
                    "euclidean", "cityblock", "manhattan",
                    "chebyshev"):
                err("hdbscan: Distance یکی از euclidean، "
                    "cityblock و chebyshev است")
            metric = t.strip().lower()
            if metric == "manhattan":
                metric = "cityblock"
        # Pairwise distances.
        if metric == "euclidean":
            sq = np.sum(X ** 2, axis=1)
            D = np.sqrt(np.maximum(
                sq[:, None] + sq[None, :] - 2.0 * (X @ X.T), 0.0))
        elif metric == "cityblock":
            D = np.sum(np.abs(X[:, None, :] - X[None, :, :]), axis=2)
        else:
            D = np.max(np.abs(X[:, None, :] - X[None, :, :]), axis=2)
        np.fill_diagonal(D, 0.0)
        sorted_d = np.sort(D, axis=1)
        core = sorted_d[:, min_samples - 1]
        # Mutual reachability and Prim MST.
        M = np.maximum(np.maximum(core[:, None], core[None, :]), D)
        np.fill_diagonal(M, np.inf)
        in_tree = np.zeros(n, dtype=bool)
        in_tree[0] = True
        best = M[0].copy()
        parent = np.zeros(n, dtype=int)
        edges = []
        for _ in range(n - 1):
            cand = np.where(in_tree, np.inf, best)
            j = int(np.argmin(cand))
            edges.append((float(best[j]), int(parent[j]), j))
            in_tree[j] = True
            upd = M[j] < best
            best = np.where(upd, M[j], best)
            parent = np.where(upd, j, parent)
        edges.sort(key=lambda e: e[0])
        # Single-linkage merge tree over the MST edges.
        # Node: dict(children, size, lam, members)
        nodes = [{"children": None, "size": 1, "lam": np.inf,
                  "members": [i]} for i in range(n)]
        comp = list(range(n))  # union-find root -> tree node id
        uf = list(range(n))

        def find(x):
            while uf[x] != x:
                uf[x] = uf[uf[x]]
                x = uf[x]
            return x

        for dist, u, v in edges:
            ru, rv = find(u), find(v)
            if ru == rv:
                continue
            lam = 1.0 / max(dist, 1e-12)
            left, right = nodes[comp[ru]], nodes[comp[rv]]
            nodes.append({
                "children": (comp[ru], comp[rv]),
                "size": left["size"] + right["size"],
                "lam": lam,
                "members": left["members"] + right["members"]})
            uf[rv] = ru
            comp[ru] = len(nodes) - 1
        root = nodes[-1]
        # Condense: clusters with birth/death lambda, fallout
        # points, child clusters and stability.
        _old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(_old_limit, 4 * n + 1000))
        clusters = []

        def condense(node, birth):
            cid = len(clusters)
            rec = {"birth": birth, "death": None,
                   "members": list(node["members"]),
                   "fallout": {}, "children": []}
            clusters.append(rec)
            current = node
            while True:
                if current["children"] is None:
                    rec["death"] = current["lam"] \
                        if np.isfinite(current["lam"]) else birth
                    break
                lam = current["lam"]
                l_id, r_id = current["children"]
                left, right = nodes[l_id], nodes[r_id]
                l_big = left["size"] >= min_cluster
                r_big = right["size"] >= min_cluster
                if l_big and r_big:
                    rec["death"] = lam
                    rec["children"] = [
                        condense(left, lam), condense(right, lam)]
                    break
                if not l_big and not r_big:
                    # The cluster dies here; points still present
                    # are its members (exit lambda = death), not
                    # fallout noise.
                    rec["death"] = lam
                    break
                small, big = (left, right) if not l_big \
                    else (right, left)
                for pt in small["members"]:
                    rec["fallout"].setdefault(pt, lam)
                current = big
            # Stability: sum over birth members of exit - birth.
            death = rec["death"] if rec["death"] is not None \
                else rec["birth"]
            rec["stability"] = float(sum(
                rec["fallout"].get(pt, death) - rec["birth"]
                for pt in rec["members"]))
            return cid

        root_cid = condense(root, 0.0)

        def select(cid):
            rec = clusters[cid]
            if method == "leaf":
                if not rec["children"]:
                    return {cid}, rec["stability"]
                chosen, total = set(), 0.0
                for child in rec["children"]:
                    sel, stab = select(child)
                    chosen |= sel
                    total += stab
                return chosen, total
            if not rec["children"]:
                return {cid}, rec["stability"]
            chosen, total = set(), 0.0
            for child in rec["children"]:
                sel, stab = select(child)
                chosen |= sel
                total += stab
            if total > rec["stability"]:
                return chosen, total
            return {cid}, rec["stability"]

        selected, _ = select(root_cid)
        if root_cid in selected and not allow_single:
            # Re-select among the root's children only.
            selected = set()
            for child in clusters[root_cid]["children"]:
                sel, _ = select(child)
                selected |= sel
        # A selected cluster whose surviving members are fewer
        # than MinClusterSize (all fell out) is not a cluster.
        final = []
        for cid in selected:
            rec = clusters[cid]
            members = [pt for pt in rec["members"]
                       if pt not in rec["fallout"]]
            if len(members) >= min_cluster:
                final.append((min(members), cid, members))
        final.sort()
        labels = np.full(n, -1.0)
        stability = []
        for label, (_, cid, members) in enumerate(final, start=1):
            for pt in members:
                labels[pt] = label
            stability.append(clusters[cid]["stability"])
        info = StructArray(
            ["NumClusters", "NoiseCount", "ClusterStability",
             "CoreDistances", "MinClusterSize", "MinSamples"],
            [[{"NumClusters": num(len(final)),
               "NoiseCount": num(int(np.sum(labels < 0))),
               "ClusterStability": np.array(stability)
                   .reshape(-1, 1) if stability
                   else np.zeros((0, 1)),
               "CoreDistances": core.reshape(-1, 1),
               "MinClusterSize": num(min_cluster),
               "MinSamples": num(min_samples)}]])
        sys.setrecursionlimit(_old_limit)
        return multi_out(it, [labels.reshape(-1, 1), info])

    return {"hdbscan": (hdbscan,
                        "[idx, info] = hdbscan(X, MinClusterSize, "
                        "'MinSamples', 5)\n"
                        "خوشه‌بندی چگالی‌محور سلسله‌مراتبی HDBSCAN: "
                        "فاصلهٔ هسته و دسترسی متقابل، درخت پوشای "
                        "کمینه، درخت متراکم با MinClusterSize "
                        "(پیش‌فرض 5) و استخراج خوشه با پایداری "
                        "(ClusterSelectionMethod برابر 'eom' یا "
                        "'leaf')؛ اپسیلون لازم نیست و خوشه‌های با "
                        "چگالی متفاوت با هم یافت می‌شوند. نویز ‎-1‎ "
                        "است. گزینه‌ها: MinSamples (پیش‌فرض برابر "
                        "MinClusterSize)، AllowSingleCluster و "
                        "Distance. info شمار خوشه و نویز و پایداری "
                        "هر خوشه را دارد. (dbscan در فاز 287 هست؛ "
                        "این جانشین سلسله‌مراتبی آن است.)\n"
                        "مثال: idx = hdbscan([0 0;0.1 0;0 0.1;9 9;"
                        "9.1 9;9 9.1;5 5], 3)",
                        (-1, 2), "یادگیری ماشین")}
