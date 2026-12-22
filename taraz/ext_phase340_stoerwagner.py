"""Phase 340: global min cut, Gomory-Hu tree, disjoint paths.

maxflow (core) and maxflow2 (phase 254) solve one s-t flow.  This
phase adds the cut questions around it: the global minimum cut of
an undirected graph (Stoer-Wagner, no terminals), the Gomory-Hu
tree encoding every pair's min cut in n-1 tree edges (built here
from pairwise min-cut values joined by a maximum spanning tree,
which the cut inequality lambda(a,c) >= min(lambda(a,b),
lambda(b,c)) proves equivalent), and the maximum set of edge- or
vertex-disjoint s-t paths (Menger), returned as actual paths.

stoerWagner / gomoryHu: C symmetric capacities, 0 = no edge.
disjointPaths: C(i,j) > 0 is a directed edge i -> j.
"""
from collections import deque


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    CellArray = H["CellArray"]
    StructArray = H["StructArray"]

    def cap(name, v, symmetric):
        if H["text_of"](v) is not None:
            raise EvalError(f"{name}: C باید ماتریس ظرفیت عددی باشد، نه رشته")
        try:
            C = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: C باید ماتریس ظرفیت عددی باشد") from None
        if not isinstance(C, np.ndarray) or C.ndim != 2 \
                or C.shape[0] != C.shape[1] or C.shape[0] == 0:
            raise EvalError(f"{name}: C باید ماتریس مربعی ناتهی باشد")
        if np.iscomplexobj(C):
            if np.any(C.imag != 0):
                raise EvalError(f"{name}: ظرفیت‌ها باید حقیقی باشند")
            C = C.real
        C = np.asarray(C, dtype=float)
        if not np.all(np.isfinite(C)):
            raise EvalError(f"{name}: ظرفیت‌ها باید متناهی باشند")
        if np.any(C < 0):
            raise EvalError(f"{name}: ظرفیت منفی نمی‌شود")
        if symmetric and not np.allclose(C, C.T, atol=1e-12):
            raise EvalError(f"{name}: C باید متقارن باشد (گراف بی‌جهت)")
        np.fill_diagonal(C, 0.0)
        return C

    def maxflow_value(C, s, t):
        """Edmonds-Karp on capacity matrix; returns (value, reachable
        set from s in the final residual graph)."""
        n = len(C)
        R = C.copy()
        flow = 0.0
        while True:
            prev = [-1] * n
            prev[s] = s
            dq = deque([s])
            while dq and prev[t] == -1:
                u = dq.popleft()
                for w in range(n):
                    if prev[w] == -1 and R[u, w] > 1e-12:
                        prev[w] = u
                        dq.append(w)
            if prev[t] == -1:
                break
            aug = float("inf")
            cur = t
            while cur != s:
                aug = min(aug, R[prev[cur], cur])
                cur = prev[cur]
            cur = t
            while cur != s:
                R[prev[cur], cur] -= aug
                R[cur, prev[cur]] += aug
                cur = prev[cur]
            flow += aug
        seen = [False] * n
        seen[s] = True
        dq = deque([s])
        while dq:
            u = dq.popleft()
            for w in range(n):
                if not seen[w] and R[u, w] > 1e-12:
                    seen[w] = True
                    dq.append(w)
        return flow, seen

    # ---------------------------------------------------- stoerWagner
    def stoer_wagner(it, a):
        if len(a) != 1:
            raise EvalError("stoerWagner یک ورودی می‌خواهد: "
                            "[value, sideA, sideB, info] = stoerWagner(C)")
        C = cap("stoerWagner", a[0], symmetric=True)
        n = len(C)
        if n < 2:
            raise EvalError("stoerWagner: دست‌کم دو گره لازم است")
        # Contract phases; groups track original vertices.
        W = C.copy()
        groups = [[i] for i in range(n)]
        alive = list(range(n))
        best_value = float("inf")
        best_side = None
        while len(alive) > 1:
            added = [alive[0]]
            in_a = {alive[0]}
            weights = {v: W[alive[0], v] for v in alive[1:]}
            prev = alive[0]
            cut_of_phase = None
            for _ in range(len(alive) - 1):
                nxt = max((v for v in alive if v not in in_a),
                          key=lambda v: weights[v])
                if len(added) == len(alive) - 1:
                    cut_of_phase = (weights[nxt], list(groups[nxt]))
                added.append(nxt)
                in_a.add(nxt)
                prev, last = prev, nxt
                for v in alive:
                    if v not in in_a:
                        weights[v] += W[nxt, v]
            s_node, t_node = added[-2], added[-1]
            if cut_of_phase[0] < best_value:
                best_value = float(cut_of_phase[0])
                best_side = cut_of_phase[1]
            # Merge t into s.
            for v in alive:
                W[s_node, v] += W[t_node, v]
                W[v, s_node] += W[v, t_node]
            W[s_node, s_node] = 0.0
            groups[s_node] = groups[s_node] + groups[t_node]
            alive.remove(t_node)
        side_a = sorted(best_side)
        side_b = sorted(set(range(n)) - set(side_a))
        if not side_b:                      # degenerate guard
            side_b = [side_a.pop()]
        num = lambda x: np.array([[float(x)]])
        info = StructArray(["NumNodes", "SizeA", "SizeB"],
                           [[{"NumNodes": num(n),
                              "SizeA": num(len(side_a)),
                              "SizeB": num(len(side_b))}]])
        return multi_out(it, [
            num(best_value),
            np.array([[x + 1] for x in side_a], dtype=float),
            np.array([[x + 1] for x in side_b], dtype=float), info])

    # ------------------------------------------------------- gomoryHu
    def gomory_hu(it, a):
        if len(a) != 1:
            raise EvalError("gomoryHu یک ورودی می‌خواهد: "
                            "[T, info] = gomoryHu(C)")
        C = cap("gomoryHu", a[0], symmetric=True)
        n = len(C)
        if n < 2:
            raise EvalError("gomoryHu: دست‌کم دو گره لازم است")
        # Pairwise min-cut values, then maximum spanning tree.
        lam = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                v, _ = maxflow_value(C, i, j)
                lam[i, j] = lam[j, i] = v
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        pairs = sorted(((lam[i, j], i, j) for i in range(n)
                        for j in range(i + 1, n)), reverse=True)
        T = np.zeros((n, n))
        nedges = 0
        for v, i, j in pairs:
            if find(i) != find(j):
                parent[find(i)] = find(j)
                T[i, j] = T[j, i] = v
                nedges += 1
                if nedges == n - 1:
                    break
        num = lambda x: np.array([[float(x)]])
        info = StructArray(["NumNodes", "NumEdges", "MinPairCut",
                            "MaxPairCut"],
                           [[{"NumNodes": num(n), "NumEdges": num(nedges),
                              "MinPairCut": num(lam[np.triu_indices(n, 1)].min()),
                              "MaxPairCut": num(lam.max())}]])
        return multi_out(it, [T, info])

    # --------------------------------------------------- disjointPaths
    def disjoint_paths(it, a):
        if len(a) not in (3, 4):
            raise EvalError("disjointPaths سه یا چهار ورودی می‌خواهد: "
                            "[k, paths, info] = disjointPaths(C, s, t, "
                            "'edge')")
        C = cap("disjointPaths", a[0], symmetric=False)
        n = len(C)

        def node(v, what):
            if H["text_of"](v) is not None:
                raise EvalError(f"disjointPaths: {what} باید شمارهٔ گره باشد")
            x = float(H["scalar"](v))
            if not np.isfinite(x) or x != int(x) or not 1 <= x <= n:
                raise EvalError(f"disjointPaths: {what} باید عدد صحیح "
                                f"میان 1 و {n} باشد")
            return int(x) - 1

        s, t = node(a[1], "مبدأ"), node(a[2], "مقصد")
        if s == t:
            raise EvalError("disjointPaths: مبدأ و مقصد یکی‌اند")
        mode = "edge"
        if len(a) == 4:
            m = H["text_of"](a[3])
            if m is None or m.strip().lower() not in ("edge", "vertex"):
                raise EvalError("disjointPaths: حالت یکی از 'edge' و "
                                "'vertex' است")
            mode = m.strip().lower()
        # Flow network with unit capacities.  Vertex mode splits
        # every intermediate vertex v into v_in -> v_out (cap 1).
        if mode == "edge":
            N = n
            src, snk = s, t
            capm = (C > 0).astype(float)
            np.fill_diagonal(capm, 0.0)
        else:
            N = 2 * n
            src, snk = 2 * s + 1, 2 * t
            capm = np.zeros((N, N))
            for v in range(n):
                if v not in (s, t):
                    capm[2 * v, 2 * v + 1] = 1.0
            for i in range(n):
                for j in range(n):
                    if i != j and C[i, j] > 0:
                        capm[2 * i + 1, 2 * j] = 1.0
            capm[2 * s, 2 * s + 1] = float(n)
            capm[2 * t, 2 * t + 1] = float(n)
        # Edmonds-Karp keeping the flow matrix for decomposition.
        R = capm.copy()
        F = np.zeros_like(capm)
        flow = 0
        while True:
            prev = [-1] * N
            prev[src] = src
            dq = deque([src])
            while dq and prev[snk] == -1:
                u = dq.popleft()
                for w in range(N):
                    if prev[w] == -1 and R[u, w] > 1e-12:
                        prev[w] = u
                        dq.append(w)
            if prev[snk] == -1:
                break
            cur = snk
            while cur != src:
                p = prev[cur]
                R[p, cur] -= 1
                R[cur, p] += 1
                if capm[p, cur] > 0:
                    F[p, cur] += 1
                else:
                    F[cur, p] -= 1
                cur = p
            flow += 1
        # Decompose unit flow into paths (original vertex numbers).
        def orig(x):
            return x if mode == "edge" else x // 2

        paths = []
        Fwork = F.copy()
        for _ in range(flow):
            path = [orig(src)]
            cur = src
            guard = 0
            while cur != snk:
                guard += 1
                if guard > 4 * N + 10:
                    raise EvalError("disjointPaths: تجزیهٔ جریان پیش نرفت")
                nxts = [w for w in range(N) if Fwork[cur, w] > 0.5]
                if not nxts:
                    raise EvalError("disjointPaths: تجزیهٔ جریان پیش نرفت")
                w = nxts[0]
                Fwork[cur, w] -= 1
                if orig(w) != path[-1]:
                    path.append(orig(w))
                cur = w
            paths.append(path)
        cells = [[np.array([[x + 1 for x in p]], dtype=float)]
                 for p in paths]
        num = lambda x: np.array([[float(x)]])
        info = StructArray(["Mode", "NumNodes"],
                           [[{"Mode": mode, "NumNodes": num(n)}]])
        return multi_out(it, [num(flow), CellArray(cells), info])

    cat = "گراف و بهینه‌سازی"
    return {
        "stoerWagner": (
            stoer_wagner,
            "[value, sideA, sideB, info] = stoerWagner(C)\n"
            "برش کمینهٔ سراسری گراف بی‌جهت C با الگوریتم اشتوئر–واگنر، "
            "بی‌نیاز از مبدأ و مقصد: value ظرفیت برش و sideA و sideB دو "
            "سوی آن‌اند. C باید متقارن باشد و صفر یعنی یالی نیست.\n"
            "مثال: [value, A, B] = stoerWagner([0 3 1; 3 0 2; 1 2 0])",
            (-1, 4), cat),
        "gomoryHu": (
            gomory_hu,
            "[T, info] = gomoryHu(C)\n"
            "درخت گوموری–هوی گراف بی‌جهت C: درختی با n-1 یال که برای هر "
            "جفت گره، برش کمینهٔ میانشان برابر کمینهٔ وزن یال روی مسیر "
            "درختی آن‌هاست؛ پس همهٔ برش‌های جفتی از یک درخت خوانده "
            "می‌شود. T ماتریس مجاورت وزن‌دار درخت است.\n"
            "مثال: [T, info] = gomoryHu([0 3 1; 3 0 2; 1 2 0])",
            (-1, 2), cat),
        "disjointPaths": (
            disjoint_paths,
            "[k, paths, info] = disjointPaths(C, s, t, 'edge')\n"
            "بیشینهٔ شمار مسیرهای گسسته از s به t (قضیهٔ منگر) و خود "
            "مسیرها: حالت 'edge' مسیرهای یال‌گسسته و 'vertex' مسیرهای "
            "رأس‌گسسته (جز دو سر) می‌دهد. C(i,j) مثبت یعنی یال جهت‌دار "
            "i به j و ظرفیت‌ها نادیده گرفته می‌شوند.\n"
            "مثال: [k, paths] = disjointPaths([0 1 1 0; 0 0 0 1; 0 0 0 1; 0 0 0 0], 1, 4)",
            (-1, 3), cat),
    }
