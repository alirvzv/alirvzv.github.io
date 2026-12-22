"""Phase 339: Floyd-Warshall, K shortest loopless paths, A*.

shortestpath (phase 255) is single-source Dijkstra/Bellman-Ford.
This phase adds all-pairs shortest paths with next-hop
reconstruction and negative-cycle detection (Floyd-Warshall), the
K shortest loopless s-t paths (Yen's algorithm), and A* search with
a user heuristic and expansion count, so heuristic quality is
measurable against plain Dijkstra.

W(i,j) finite is a directed edge i->j of that weight (0 and, for
Floyd-Warshall, negatives are real edges); Inf means no edge.
"""
import heapq


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    CellArray = H["CellArray"]
    StructArray = H["StructArray"]

    def mat(name, v):
        if H["text_of"](v) is not None:
            raise EvalError(f"{name}: W باید ماتریس وزن عددی باشد، نه رشته")
        try:
            W = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: W باید ماتریس وزن عددی باشد") from None
        if not isinstance(W, np.ndarray) or W.ndim != 2 \
                or W.shape[0] != W.shape[1] or W.shape[0] == 0:
            raise EvalError(f"{name}: W باید ماتریس مربعی ناتهی باشد")
        if np.iscomplexobj(W):
            if np.any(W.imag != 0):
                raise EvalError(f"{name}: وزن‌ها باید حقیقی باشند")
            W = W.real
        W = np.asarray(W, dtype=float)
        if np.any(np.isnan(W)):
            raise EvalError(f"{name}: W نباید NaN داشته باشد؛ نبودن یال "
                            "را با Inf نشان بده")
        return W

    def node(name, v, n, what):
        if H["text_of"](v) is not None:
            raise EvalError(f"{name}: {what} باید شمارهٔ گره باشد")
        x = float(H["scalar"](v))
        if not np.isfinite(x) or x != int(x) or not 1 <= x <= n:
            raise EvalError(f"{name}: {what} باید عدد صحیح میان 1 و "
                            f"{n} باشد")
        return int(x) - 1

    def dijkstra(W, s, t, banned_nodes=frozenset(),
                 banned_edges=frozenset()):
        n = len(W)
        dist = [float("inf")] * n
        pred = [-1] * n
        dist[s] = 0.0
        pq = [(0.0, s)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            if u == t:
                break
            for w in range(n):
                if w == u or not np.isfinite(W[u, w]):
                    continue
                if w in banned_nodes or (u, w) in banned_edges:
                    continue
                if d + W[u, w] < dist[w] - 1e-12:
                    dist[w] = d + W[u, w]
                    pred[w] = u
                    heapq.heappush(pq, (dist[w], w))
        if dist[t] == float("inf"):
            return None, float("inf")
        path = []
        cur = t
        while cur != -1:
            path.append(cur)
            cur = pred[cur]
        path.reverse()
        return path, dist[t]

    def path_cost(W, path):
        return float(sum(W[path[i], path[i + 1]]
                         for i in range(len(path) - 1)))

    def floyd(it, a):
        if len(a) != 1:
            raise EvalError("floydwarshall یک ورودی می‌خواهد: "
                            "[D, nxt, info] = floydwarshall(W)")
        W = mat("floydwarshall", a[0])
        n = len(W)
        D = W.copy()
        np.fill_diagonal(D, np.minimum(np.diag(D), 0.0))
        nxt = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i == j:
                    nxt[i, j] = i + 1
                elif np.isfinite(W[i, j]):
                    nxt[i, j] = j + 1
        for k in range(n):
            # Vectorised relaxation through k.
            via = D[:, [k]] + D[[k], :]
            better = via < D - 1e-12
            if better.any():
                D = np.where(better, via, D)
                nxt = np.where(better, nxt[:, [k]], nxt)
        neg = [i + 1 for i in range(n) if D[i, i] < -1e-9]
        if neg:
            raise EvalError("floydwarshall: چرخهٔ منفی هست (از گره‌های "
                            + " و ".join(str(x) for x in neg)
                            + " می‌گذرد) و کوتاه‌ترین مسیر معنا ندارد")
        num = lambda x: np.array([[float(x)]])
        finite = np.isfinite(D)
        info = StructArray(
            ["NumNodes", "NumReachablePairs", "Diameter"],
            [[{"NumNodes": num(n),
               "NumReachablePairs": num(int(finite.sum())),
               "Diameter": num(np.max(D[finite]) if finite.any() else 0)}]])
        return multi_out(it, [D, nxt, info])

    def kshortest(it, a):
        if len(a) != 4:
            raise EvalError("kshortestpaths چهار ورودی می‌خواهد: "
                            "[paths, costs, info] = "
                            "kshortestpaths(W, s, t, K)")
        W = mat("kshortestpaths", a[0])
        n = len(W)
        if np.any(W[np.isfinite(W)] < 0):
            raise EvalError("kshortestpaths: وزن منفی نمی‌شود "
                            "(الگوریتم Yen بر دایکسترا سوار است)")
        s = node("kshortestpaths", a[1], n, "مبدأ")
        t = node("kshortestpaths", a[2], n, "مقصد")
        if s == t:
            raise EvalError("kshortestpaths: مبدأ و مقصد یکی‌اند")
        K = node("kshortestpaths", a[3], 10 ** 9, "K")
        K += 1
        first, _ = dijkstra(W, s, t)
        if first is None:
            raise EvalError(f"kshortestpaths: از {s + 1} به {t + 1} "
                            "مسیری نیست")
        A_paths = [first]
        candidates = []          # heap of (cost, path tuple)
        seen = {tuple(first)}
        for _ in range(1, K):
            prev_path = A_paths[-1]
            for spur_idx in range(len(prev_path) - 1):
                spur = prev_path[spur_idx]
                root = prev_path[:spur_idx + 1]
                banned_edges = set()
                for p in A_paths:
                    if len(p) > spur_idx + 1 and \
                            p[:spur_idx + 1] == root:
                        banned_edges.add((p[spur_idx],
                                          p[spur_idx + 1]))
                banned_nodes = frozenset(root[:-1])
                spur_path, _ = dijkstra(W, spur, t, banned_nodes,
                                        frozenset(banned_edges))
                if spur_path is None:
                    continue
                total_path = root[:-1] + spur_path
                if tuple(total_path) in seen:
                    continue
                seen.add(tuple(total_path))
                heapq.heappush(candidates,
                               (path_cost(W, total_path),
                                tuple(total_path)))
            if not candidates:
                break
            _, nxt_path = heapq.heappop(candidates)
            A_paths.append(list(nxt_path))
        costs = np.array([[path_cost(W, p)] for p in A_paths])
        cells = [[np.array([[x + 1 for x in p]], dtype=float)]
                 for p in A_paths]
        num = lambda x: np.array([[float(x)]])
        info = StructArray(["Requested", "Found"],
                           [[{"Requested": num(K),
                              "Found": num(len(A_paths))}]])
        return multi_out(it, [CellArray(cells), costs, info])

    def astar(it, a):
        if len(a) not in (3, 4):
            raise EvalError("astarpath سه یا چهار ورودی می‌خواهد: "
                            "[dist, path, info] = astarpath(W, s, t, h)")
        W = mat("astarpath", a[0])
        n = len(W)
        if np.any(W[np.isfinite(W)] < 0):
            raise EvalError("astarpath: وزن منفی نمی‌شود")
        s = node("astarpath", a[1], n, "مبدأ")
        t = node("astarpath", a[2], n, "مقصد")
        if len(a) == 4:
            if H["text_of"](a[3]) is not None:
                raise EvalError("astarpath: h باید بردار عددی باشد")
            h = np.asarray(H["as_array"](a[3]), dtype=float).ravel()
            if h.size != n or not np.all(np.isfinite(h)):
                raise EvalError(f"astarpath: h باید {n} مقدار متناهی "
                                "داشته باشد")
            if np.any(h < 0):
                raise EvalError("astarpath: مقادیر h نباید منفی باشند")
        else:
            h = np.zeros(n)
        g = [float("inf")] * n
        pred = [-1] * n
        closed = [False] * n
        g[s] = 0.0
        pq = [(h[s], 0.0, s)]
        expanded = 0
        while pq:
            f, gu, u = heapq.heappop(pq)
            if closed[u]:
                continue
            closed[u] = True
            expanded += 1
            if u == t:
                break
            for w in range(n):
                if w == u or not np.isfinite(W[u, w]) or closed[w]:
                    continue
                ng = gu + W[u, w]
                if ng < g[w] - 1e-12:
                    g[w] = ng
                    pred[w] = u
                    heapq.heappush(pq, (ng + h[w], ng, w))
        if g[t] == float("inf"):
            raise EvalError(f"astarpath: از {s + 1} به {t + 1} مسیری نیست")
        path = []
        cur = t
        while cur != -1:
            path.append(cur)
            cur = pred[cur]
        path.reverse()
        num = lambda x: np.array([[float(x)]])
        info = StructArray(["ExpandedNodes", "NumNodes"],
                           [[{"ExpandedNodes": num(expanded),
                              "NumNodes": num(n)}]])
        return multi_out(it, [num(g[t]),
                              np.array([[p + 1 for p in path]],
                                       dtype=float), info])

    cat = "گراف و بهینه‌سازی"
    return {
        "floydwarshall": (
            floyd,
            "[D, nxt, info] = floydwarshall(W)\n"
            "کوتاه‌ترین مسیر همهٔ جفت‌ها با فلوید–وارشال: D(i,j) فاصلهٔ "
            "i تا j (Inf یعنی دسترس‌ناپذیر) و nxt(i,j) نخستین گام مسیر "
            "بهینه است (0 اگر مسیری نیست)؛ وزن منفی مجاز است ولی چرخهٔ "
            "منفی خطاست. info.Diameter بزرگ‌ترین فاصلهٔ متناهی است.\n"
            "مثال: [D, nxt] = floydwarshall([0 3 inf; inf 0 1; inf inf 0])",
            (-1, 3), cat),
        "kshortestpaths": (
            kshortest,
            "[paths, costs, info] = kshortestpaths(W, s, t, K)\n"
            "K مسیر کوتاه بی‌حلقه از s به t با الگوریتم Yen، به ترتیب "
            "صعودی هزینه؛ paths سلولی از بردار گره‌ها و costs هزینهٔ هر "
            "مسیر است. اگر مسیر کمتری باشد همان‌ها برمی‌گردد و "
            "info.Found شمارشان است. وزن منفی نمی‌شود.\n"
            "مثال: [paths, costs] = kshortestpaths([0 1 4; inf 0 1; inf inf 0], 1, 3, 2)",
            (-1, 3), cat),
        "astarpath": (
            astar,
            "[dist, path, info] = astarpath(W, s, t, h)\n"
            "جست‌وجوی A* از s به t با هیوریستیک h (برآورد فاصلهٔ هر گره "
            "تا t؛ پیش‌فرض صفر یعنی دایکسترا). با h پذیرفتنی مسیر "
            "بهینه است و info.ExpandedNodes شمار گره‌های گسترش‌یافته را "
            "برای سنجش کیفیت هیوریستیک می‌دهد. وزن منفی نمی‌شود.\n"
            "مثال: [dist, path] = astarpath([0 1 4; inf 0 1; inf inf 0], 1, 3, [2 1 0])",
            (-1, 3), cat),
    }
