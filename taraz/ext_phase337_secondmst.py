"""Phase 337: second-best MST, maximum spanning tree, Boruvka.

minspantree (Prim, phase 193) and mstkruskal (Kruskal/Prim, phase
256) build the minimum spanning tree.  This phase adds what
sensitivity analysis needs next: the second-best spanning tree (the
cheapest tree with a different edge set, found by the best single
edge swap against the MST, with the swap reported), the maximum
spanning forest, and Boruvka's algorithm with its phase count
(the parallel-friendly MST construction).

W(i,j) is the undirected edge weight; Inf means no edge, 0 is a
real zero-weight edge, NaN is an error.
"""
from collections import deque


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def edges_of(name, v):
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
        n = len(W)
        edges = []
        for i in range(n):
            for j in range(i + 1, n):
                x, y = W[i, j], W[j, i]
                fx, fy = np.isfinite(x), np.isfinite(y)
                if fx and fy and abs(x - y) > 1e-12 * max(1, abs(x)):
                    raise EvalError(
                        f"{name}: W باید متقارن باشد؛ W({i + 1},{j + 1})"
                        f" با W({j + 1},{i + 1}) نمی‌خواند")
                if fx or fy:
                    edges.append((i, j, float(x if fx else y)))
        return n, edges

    def kruskal(n, edges, reverse=False):
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        chosen = []
        for u, v, w in sorted(edges, key=lambda e: e[2],
                              reverse=reverse):
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
                chosen.append((u, v, w))
        ncomp = len({find(i) for i in range(n)})
        return chosen, ncomp

    def pack(name, n, chosen, ncomp, extra_fields, extra_row):
        T = np.full((n, n), np.inf)
        np.fill_diagonal(T, 0.0)
        for u, v, w in chosen:
            T[u, v] = T[v, u] = w
        E = (np.array([[u + 1, v + 1, w] for u, v, w in chosen],
                      dtype=float) if chosen else np.empty((0, 3)))
        total = float(sum(w for _, _, w in chosen))
        num = lambda x: np.array([[float(x)]])
        fields = ["NumNodes", "NumEdges", "NumComponents", "IsForest"] \
            + extra_fields
        row = {"NumNodes": num(n), "NumEdges": num(len(chosen)),
               "NumComponents": num(ncomp),
               "IsForest": H["logical_scalar"](ncomp > 1)}
        row.update(extra_row)
        info = StructArray(fields, [[row]])
        return [T, num(total), E, info]

    def secondmst(it, a):
        if len(a) != 1:
            raise EvalError("secondmst یک ورودی می‌خواهد: "
                            "[T, total, edges, info] = secondmst(W)")
        n, edges = edges_of("secondmst", a[0])
        mst, ncomp = kruskal(n, edges)
        if ncomp > 1:
            raise EvalError("secondmst: گراف ناهمبند است و درخت پوشا "
                            "ندارد؛ نخست مؤلفه‌ها را جدا کن")
        in_mst = {(u, v) for u, v, _ in mst}
        # Tree adjacency with edge weights for path queries.
        adj = [[] for _ in range(n)]
        for u, v, w in mst:
            adj[u].append((v, w))
            adj[v].append((u, w))
        mst_total = sum(w for _, _, w in mst)
        best = None        # (total, swap_in, swap_out)
        for u, v, w in edges:
            if (u, v) in in_mst:
                continue
            # BFS path u -> v in the tree; find its heaviest edge.
            prev = {u: None}
            dq = deque([u])
            while dq:
                cur = dq.popleft()
                if cur == v:
                    break
                for nb, wt in adj[cur]:
                    if nb not in prev:
                        prev[nb] = (cur, wt)
                        dq.append(nb)
            path_edges = []
            cur = v
            while prev[cur] is not None:
                p, wt = prev[cur]
                path_edges.append((min(p, cur), max(p, cur), wt))
                cur = p
            out_edge = max(path_edges, key=lambda e: e[2])
            total = mst_total - out_edge[2] + w
            if best is None or total < best[0] - 1e-12:
                best = (total, (u, v, w), out_edge)
        if best is None:
            raise EvalError("secondmst: گراف خودش درخت است و درخت "
                            "پوشای دومی ندارد")
        total, swap_in, swap_out = best
        chosen = [e for e in mst
                  if (e[0], e[1]) != (swap_out[0], swap_out[1])]
        chosen.append(swap_in)
        chosen.sort()
        num = lambda x: np.array([[float(x)]])
        return multi_out(it, pack(
            "secondmst", n, chosen, 1,
            ["MstWeight", "WeightIncrease", "SwapIn", "SwapOut"],
            {"MstWeight": num(mst_total),
             "WeightIncrease": num(total - mst_total),
             "SwapIn": np.array([[swap_in[0] + 1, swap_in[1] + 1,
                                  swap_in[2]]], dtype=float),
             "SwapOut": np.array([[swap_out[0] + 1, swap_out[1] + 1,
                                   swap_out[2]]], dtype=float)}))

    def maxspantree(it, a):
        if len(a) != 1:
            raise EvalError("maxspantree یک ورودی می‌خواهد: "
                            "[T, total, edges, info] = maxspantree(W)")
        n, edges = edges_of("maxspantree", a[0])
        chosen, ncomp = kruskal(n, edges, reverse=True)
        chosen.sort()
        return multi_out(it, pack("maxspantree", n, chosen, ncomp,
                                  [], {}))

    def boruvka(it, a):
        if len(a) != 1:
            raise EvalError("boruvka یک ورودی می‌خواهد: "
                            "[T, total, edges, info] = boruvka(W)")
        n, edges = edges_of("boruvka", a[0])
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        chosen = []
        phases = 0
        while True:
            # Cheapest outgoing edge of every component.
            best = {}
            for u, v, w in edges:
                ru, rv = find(u), find(v)
                if ru == rv:
                    continue
                for r in (ru, rv):
                    if r not in best or w < best[r][2]:
                        best[r] = (u, v, w)
            if not best:
                break
            phases += 1
            added = 0
            for u, v, w in sorted(set(best.values())):
                ru, rv = find(u), find(v)
                if ru != rv:
                    parent[ru] = rv
                    chosen.append((u, v, w))
                    added += 1
            if added == 0:
                break
        ncomp = len({find(i) for i in range(n)})
        chosen.sort()
        num = lambda x: np.array([[float(x)]])
        return multi_out(it, pack(
            "boruvka", n, chosen, ncomp, ["NumPhases"],
            {"NumPhases": num(phases)}))

    cat = "گراف و بهینه‌سازی"
    return {
        "secondmst": (
            secondmst,
            "[T, total, edges, info] = secondmst(W)\n"
            "دومین درخت پوشای کمینهٔ گراف بی‌جهت W (Inf یعنی یالی "
            "نیست): ارزان‌ترین درخت پوشا با مجموعهٔ یال متفاوت از "
            "درخت کمینه، با بهترین تعویض تک‌یالی. info وزن درخت "
            "کمینه، افزایش وزن و یال‌های واردشده و خارج‌شده را دارد؛ "
            "گراف ناهمبند یا خودِ درخت خطاست.\n"
            "مثال: [T, total] = secondmst([0 1 2; 1 0 1; 2 1 0])",
            (-1, 4), cat),
        "maxspantree": (
            maxspantree,
            "[T, total, edges, info] = maxspantree(W)\n"
            "درخت (یا جنگل) پوشای بیشینهٔ گراف بی‌جهت W با کراسکال "
            "نزولی؛ T ماتریس مجاورت درخت با Inf در جای نبود یال، total "
            "مجموع وزن و edges سطرهای [u v w] است.\n"
            "مثال: [T, total] = maxspantree([0 1 2; 1 0 1; 2 1 0])",
            (-1, 4), cat),
        "boruvka": (
            boruvka,
            "[T, total, edges, info] = boruvka(W)\n"
            "درخت پوشای کمینه با الگوریتم بوروفکا: در هر فاز هر مؤلفه "
            "ارزان‌ترین یال خروجی‌اش را برمی‌گزیند و مؤلفه‌ها دست‌کم "
            "نصف می‌شوند؛ info.NumPhases شمار فازهاست. خروجی مانند "
            "maxspantree است و گراف ناهمبند جنگل می‌دهد.\n"
            "مثال: [T, total, edges, info] = boruvka([0 1 2; 1 0 1; 2 1 0])",
            (-1, 4), cat),
    }
