"""Phase 192: graph centrality (degree / closeness / betweenness /
eigenvector / pagerank) and connected components (conncomp) on an
adjacency matrix.  A(i,j) ~= 0 is an edge i->j; for weighted kinds the
entry is the weight (distance for closeness/betweenness)."""
import heapq
from collections import deque


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _adj(name, v):
        A = np.asarray(H["as_array"](v), dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
            raise EvalError(f"{name}: ماتریس مجاورت باید مربعی و ناتهی باشد")
        if not np.isfinite(A).all():
            raise EvalError(f"{name}: وزن‌های مجاورت باید متناهی باشند")
        if (A < 0).any():
            raise EvalError(f"{name}: وزن منفی در مجاورت نمی‌شود")
        return A

    def _opts(name, rest, allowed):
        return H["name_value"](name, list(rest), allowed)

    def _flag(name, opts, key, default=False):
        if key not in opts:
            return default
        v = opts[key]
        t = H["text_of"](v)
        if t is not None:
            if t.strip().lower() in ("true", "on", "yes"):
                return True
            if t.strip().lower() in ("false", "off", "no"):
                return False
            raise EvalError(f"{name}: {key} باید true یا false باشد")
        return H["scalar"](v) != 0

    def _neighbours(A, directed):
        n = A.shape[0]
        adj = [[] for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i != j and A[i, j] > 0:
                    adj[i].append((j, A[i, j]))
                    if not directed and A[j, i] == 0:
                        adj[j].append((i, A[i, j]))
        return adj

    def _dijkstra(adj, s):
        n = len(adj)
        dist = [float("inf")] * n
        dist[s] = 0.0
        pq = [(0.0, s)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for w, wt in adj[u]:
                if d + wt < dist[w] - 1e-15:
                    dist[w] = d + wt
                    heapq.heappush(pq, (dist[w], w))
        return dist

    def _betweenness(adj, directed):
        """Brandes' algorithm, weighted; normalised to [0,1] for the
        undirected case by (n-1)(n-2)/2 and directed by (n-1)(n-2),
        as MATLAB centrality(...,'betweenness') does."""
        n = len(adj)
        cb = [0.0] * n
        for s in range(n):
            stack, pred = [], [[] for _ in range(n)]
            sigma = [0.0] * n
            sigma[s] = 1.0
            dist = [float("inf")] * n
            dist[s] = 0.0
            pq = [(0.0, s)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist[u]:
                    continue
                stack.append(u)
                for w, wt in adj[u]:
                    nd = d + wt
                    if nd < dist[w] - 1e-12:
                        dist[w] = nd
                        heapq.heappush(pq, (nd, w))
                        sigma[w] = sigma[u]
                        pred[w] = [u]
                    elif abs(nd - dist[w]) <= 1e-12:
                        sigma[w] += sigma[u]
                        pred[w].append(u)
            delta = [0.0] * n
            while stack:
                w = stack.pop()
                for u in pred[w]:
                    if sigma[w] > 0:
                        delta[u] += (sigma[u] / sigma[w]) * (1 + delta[w])
                if w != s:
                    cb[w] += delta[w]
        if n > 2:
            norm = (n - 1) * (n - 2)
            if not directed:
                cb = [c / norm for c in cb]  # pairs counted twice
            else:
                cb = [c / norm for c in cb]
        return np.array(cb)

    def centrality(it, a):
        if len(a) < 2:
            raise EvalError(
                "centrality: centrality(A, 'degree') و مانند آن؛ "
                "گونه‌ها: degree و incloseness و outcloseness و "
                "closeness و betweenness و eigenvector و pagerank")
        A = _adj("centrality", a[0])
        kind = H["text_of"](a[1])
        if kind is None:
            raise EvalError("centrality: گونهٔ مرکزیت رشته است")
        kind = kind.strip().lower()
        opts = _opts("centrality", a[2:],
                     ["Directed", "Damping", "Weights"])
        directed = _flag("centrality", opts, "Directed")
        use_weights = _flag("centrality", opts, "Weights", True)
        n = A.shape[0]
        W = A if use_weights else (A > 0).astype(float)
        adj = _neighbours(W, directed)
        if kind == "degree":
            if directed:
                out = ((A > 0).sum(axis=1) + (A > 0).sum(axis=0))
            else:
                M = ((A + A.T) > 0)
                np.fill_diagonal(M, False)
                out = M.sum(axis=1).astype(float)
        elif kind in ("closeness", "outcloseness", "incloseness"):
            # Wasserman-Faust closeness: reachable fraction scaled by
            # (reachable-1)/sum of distances; incloseness runs on the
            # reversed graph.  Undirected: all three coincide.
            radj = _neighbours(W.T, directed) \
                if kind == "incloseness" else adj
            out = np.zeros(n)
            for s in range(n):
                dist = _dijkstra(radj, s)
                reach = [d for i, d in enumerate(dist)
                         if i != s and np.isfinite(d)]
                if reach and sum(reach) > 0:
                    out[s] = (len(reach) / (n - 1)) * \
                        (len(reach) / sum(reach)) if n > 1 else 0.0
        elif kind == "betweenness":
            out = _betweenness(adj, directed)
        elif kind == "eigenvector":
            # dominant eigenvector of A' (importance flows along
            # in-edges); power iteration with a shift so bipartite
            # graphs still converge, then L2-normalised
            M = W.T if directed else np.maximum(W, W.T)
            np.fill_diagonal(M, 0.0)
            if not M.any():
                raise EvalError("centrality: گراف بی‌یال مرکزیت "
                                "بردارویژه ندارد")
            x = np.ones(n) / np.sqrt(n)
            for _ in range(10000):
                y = M @ x + x          # shift by I: same eigenvectors
                y = y / np.linalg.norm(y)
                if np.linalg.norm(y - x) < 1e-13:
                    x = y
                    break
                x = y
            out = np.abs(x)
        elif kind == "pagerank":
            d = H["scalar"](opts["Damping"]) if "Damping" in opts \
                else 0.85
            if not 0 < d < 1:
                raise EvalError("centrality: Damping میان 0 و 1 است")
            M = W if directed else np.maximum(W, W.T)
            np.fill_diagonal(M, 0.0)
            out_deg = M.sum(axis=1)
            # column-stochastic transition; dangling nodes spread evenly
            P = np.where(out_deg[:, None] > 0,
                         M / np.maximum(out_deg, 1e-300)[:, None],
                         1.0 / n)
            x = np.ones(n) / n
            for _ in range(10000):
                y = (1 - d) / n + d * (P.T @ x)
                if np.linalg.norm(y - x, 1) < 1e-14:
                    x = y
                    break
                x = y
            out = x
        else:
            raise EvalError(
                f"centrality: گونهٔ '{kind}' شناخته نیست؛ degree و "
                "closeness و betweenness و eigenvector و pagerank")
        return np.asarray(out, dtype=float).reshape(-1, 1)

    def conncomp(it, a):
        if len(a) < 1:
            raise EvalError("conncomp: conncomp(A) با گزینهٔ "
                            "'Type','weak' یا 'strong'")
        A = _adj("conncomp", a[0])
        opts = _opts("conncomp", a[1:], ["Type", "Directed"])
        typ = H["text_of"](opts["Type"]).strip().lower() \
            if "Type" in opts else "weak"
        if typ not in ("weak", "strong"):
            raise EvalError("conncomp: Type یکی از 'weak' و 'strong' است")
        n = A.shape[0]
        adj = _neighbours((A > 0).astype(float),
                          directed=(typ == "strong"))
        # isolated vertices are their own component; self-loops ignored
        bins = [0] * n
        comp = 0
        if typ == "weak":
            seen = [False] * n
            for s in range(n):
                if seen[s]:
                    continue
                comp += 1
                dq = deque([s])
                seen[s] = True
                while dq:
                    u = dq.popleft()
                    bins[u] = comp
                    for w, _ in adj[u]:
                        if not seen[w]:
                            seen[w] = True
                            dq.append(w)
        else:
            # Kosaraju
            radj = [[] for _ in range(n)]
            for u in range(n):
                for w, _ in adj[u]:
                    radj[w].append(u)
            seen = [False] * n
            order = []
            for s in range(n):
                if seen[s]:
                    continue
                stack = [(s, 0)]
                seen[s] = True
                while stack:
                    u, idx = stack[-1]
                    if idx < len(adj[u]):
                        stack[-1] = (u, idx + 1)
                        w = adj[u][idx][0]
                        if not seen[w]:
                            seen[w] = True
                            stack.append((w, 0))
                    else:
                        order.append(u)
                        stack.pop()
            for s in reversed(order):
                if bins[s]:
                    continue
                comp += 1
                dq = deque([s])
                bins[s] = comp
                while dq:
                    u = dq.popleft()
                    for w in radj[u]:
                        if not bins[w]:
                            bins[w] = comp
                            dq.append(w)
            # renumber by first appearance for a stable reading
            remap, nxt = {}, 0
            for i in range(n):
                if bins[i] not in remap:
                    nxt += 1
                    remap[bins[i]] = nxt
                bins[i] = remap[bins[i]]
            comp = nxt
        sizes = [bins.count(k) for k in range(1, comp + 1)]
        return H["multi_out"](it, [
            np.array([bins], dtype=float),
            np.array([sizes], dtype=float)])

    cat = "جعبه‌ابزار مهندسی صنایع"
    return {
        "centrality": (centrality,
            "c = centrality(A, kind, 'Directed', tf, 'Damping', d)\n"
            "مرکزیت گره‌ها از ماتریس مجاورت A (A(i,j) یال i به j و وزن آن). kind یکی از 'degree' و 'closeness' و 'incloseness' و 'outcloseness' و 'betweenness' و 'eigenvector' و 'pagerank' است. پیش‌فرض بی‌جهت است (مجاورت متقارن خوانده می‌شود) و 'Directed',true جهت را نگه می‌دارد. closeness و betweenness وزن را فاصله می‌گیرند ('Weights',false یعنی بی‌وزن) و betweenness نرمال‌شده در [0,1] است؛ eigenvector نرمال L2 و pagerank با Damping پیش‌فرض 0.85 جمعش 1 است. خروجی ستونی است.\n"
            "مثال: c = centrality([0 1 0; 1 0 1; 0 1 0], 'betweenness')",
            (-1, 1), cat),
        "conncomp": (conncomp,
            "[bins, sizes] = conncomp(A, 'Type', 'weak')\n"
            "مؤلفه‌های همبند گراف مجاورت A: bins(i) شمارهٔ مؤلفهٔ گرهٔ i (به ترتیب نخستین ظهور) و sizes اندازهٔ هر مؤلفه. 'weak' پیش‌فرض جهت را نادیده می‌گیرد و 'strong' مؤلفهٔ قوی جهت‌دار (رسیدن دوطرفه) می‌دهد؛ گرهٔ تنها مؤلفهٔ خودش است.\n"
            "مثال: [bins, sizes] = conncomp([0 1 0 0; 0 0 0 0; 0 0 0 1; 0 0 0 0])",
            (-1, 2), cat),
    }
