"""Phase 338: DAG longest path, DAG test, reachability.

toposort (phase 193) orders a DAG and reports levels.  This phase
adds the weighted critical path through a DAG (longest path, the
project-scheduling core, negative weights allowed), an isdag test
that returns an explicit cycle when the answer is no, and the full
reachability (transitive closure) matrix by bitset Warshall.

daglongestpath: W(i,j) finite is an edge i->j of that weight
(0 and negatives are real edges), Inf means no edge.
isdag/reachability: A(i,j) ~= 0 is an edge i->j.
"""
from collections import deque


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def mat(name, v):
        if H["text_of"](v) is not None:
            raise EvalError(f"{name}: ماتریس باید عددی باشد، نه رشته")
        try:
            A = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: ماتریس باید عددی باشد") from None
        if not isinstance(A, np.ndarray) or A.ndim != 2 \
                or A.shape[0] != A.shape[1] or A.shape[0] == 0:
            raise EvalError(f"{name}: ماتریس باید مربعی و ناتهی باشد")
        if np.iscomplexobj(A):
            if np.any(A.imag != 0):
                raise EvalError(f"{name}: وزن‌ها باید حقیقی باشند")
            A = A.real
        A = np.asarray(A, dtype=float)
        if np.any(np.isnan(A)):
            raise EvalError(f"{name}: NaN در ماتریس نمی‌شود")
        return A

    def topo(name, adj):
        """Kahn order (smallest index first) or raise with a cycle."""
        n = len(adj)
        indeg = [0] * n
        for u in range(n):
            for w in adj[u]:
                indeg[w] += 1
        ready = deque([i for i in range(n) if indeg[i] == 0])
        order = []
        while ready:
            u = ready.popleft()
            order.append(u)
            nxt = []
            for w in adj[u]:
                indeg[w] -= 1
                if indeg[w] == 0:
                    nxt.append(w)
            ready.extend(sorted(nxt))
        if len(order) < n:
            cyc = find_cycle(adj)
            raise EvalError(
                f"{name}: گراف چرخه دارد و DAG نیست؛ یک چرخه: "
                + " -> ".join(str(c + 1) for c in cyc))
        return order

    def find_cycle(adj):
        n = len(adj)
        state = [0] * n          # 0 unvisited 1 in stack 2 done
        stack = []

        def dfs(u):
            state[u] = 1
            stack.append(u)
            for w in adj[u]:
                if state[w] == 1:
                    i = stack.index(w)
                    return stack[i:] + [w]
                if state[w] == 0:
                    got = dfs(w)
                    if got:
                        return got
            stack.pop()
            state[u] = 2
            return None

        import sys
        _old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(_old_limit, 4 * n + 100))
        try:
            for s in range(n):
                if state[s] == 0:
                    got = dfs(s)
                    if got:
                        return got
            return []
        finally:
            sys.setrecursionlimit(_old_limit)

    def node(name, v, n, what):
        if H["text_of"](v) is not None:
            raise EvalError(f"{name}: {what} باید شمارهٔ گره باشد")
        x = float(H["scalar"](v))
        if not np.isfinite(x) or x != int(x) or not 1 <= x <= n:
            raise EvalError(f"{name}: {what} باید عدد صحیح میان 1 و "
                            f"{n} باشد")
        return int(x) - 1

    def daglongestpath(it, a):
        if len(a) not in (1, 3):
            raise EvalError("daglongestpath یک یا سه ورودی می‌خواهد: "
                            "[dist, path, info] = daglongestpath(W) یا "
                            "daglongestpath(W, s, t)")
        W = mat("daglongestpath", a[0])
        n = len(W)
        adj = [[j for j in range(n) if i != j and np.isfinite(W[i, j])]
               for i in range(n)]
        if any(np.isfinite(W[i, i]) for i in range(n)):
            raise EvalError("daglongestpath: یال حلقه‌ای روی قطر چرخه "
                            "است و DAG نیست")
        order = topo("daglongestpath", adj)
        if len(a) == 3:
            s = node("daglongestpath", a[1], n, "مبدأ")
            t = node("daglongestpath", a[2], n, "مقصد")
            dist = [float("-inf")] * n
            pred = [-1] * n
            dist[s] = 0.0
            for u in order:
                if dist[u] == float("-inf"):
                    continue
                for w in adj[u]:
                    if dist[u] + W[u, w] > dist[w]:
                        dist[w] = dist[u] + W[u, w]
                        pred[w] = u
            if dist[t] == float("-inf"):
                raise EvalError(f"daglongestpath: از {s + 1} به {t + 1} "
                                "مسیری نیست")
            path = []
            cur = t
            while cur != -1:
                path.append(cur)
                cur = pred[cur]
            path.reverse()
            total = dist[t]
        else:
            # Critical path anywhere: longest path ending at each
            # node, sources start at 0.
            dist = [0.0] * n
            pred = [-1] * n
            for u in order:
                for w in adj[u]:
                    if dist[u] + W[u, w] > dist[w]:
                        dist[w] = dist[u] + W[u, w]
                        pred[w] = u
            t = int(np.argmax(dist))
            total = dist[t]
            path = []
            cur = t
            while cur != -1:
                path.append(cur)
                cur = pred[cur]
            path.reverse()
        num = lambda x: np.array([[float(x)]])
        info = StructArray(
            ["NumNodes", "NumEdges", "PathLength", "StartNode",
             "EndNode"],
            [[{"NumNodes": num(n),
               "NumEdges": num(sum(len(x) for x in adj)),
               "PathLength": num(len(path) - 1),
               "StartNode": num(path[0] + 1),
               "EndNode": num(path[-1] + 1)}]])
        return multi_out(it, [num(total),
                              np.array([[p + 1 for p in path]],
                                       dtype=float), info])

    def isdag(it, a):
        if len(a) != 1:
            raise EvalError("isdag یک ورودی می‌خواهد: [tf, cycle] = "
                            "isdag(A)")
        A = mat("isdag", a[0])
        n = len(A)
        adj = [[j for j in range(n) if A[i, j] != 0] for i in range(n)]
        cyc = find_cycle(adj)
        tf = H["logical_scalar"](not cyc)
        cyc_arr = (np.array([[c + 1 for c in cyc]], dtype=float)
                   if cyc else np.empty((1, 0)))
        return multi_out(it, [tf, cyc_arr])

    def reachability(it, a):
        if len(a) != 1:
            raise EvalError("reachability یک ورودی می‌خواهد: "
                            "[R, info] = reachability(A)")
        A = mat("reachability", a[0])
        n = len(A)
        # Bitset Warshall: reach[i] as a Python int bitmask.
        reach = [0] * n
        for i in range(n):
            bits = 1 << i
            for j in range(n):
                if A[i, j] != 0:
                    bits |= 1 << j
            reach[i] = bits
        for k in range(n):
            rk = reach[k]
            bit_k = 1 << k
            for i in range(n):
                if reach[i] & bit_k:
                    reach[i] |= rk
        R = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in range(n):
                R[i, j] = bool(reach[i] >> j & 1)
        num = lambda x: np.array([[float(x)]])
        pairs = int(R.sum())
        info = StructArray(
            ["NumNodes", "NumReachablePairs", "IsStronglyConnected"],
            [[{"NumNodes": num(n), "NumReachablePairs": num(pairs),
               "IsStronglyConnected": H["logical_scalar"](
                   pairs == n * n)}]])
        return multi_out(it, [R, info])

    cat = "گراف و بهینه‌سازی"
    return {
        "daglongestpath": (
            daglongestpath,
            "[dist, path, info] = daglongestpath(W)  یا  daglongestpath(W, s, t)\n"
            "بلندترین مسیر (مسیر بحرانی) در گراف جهت‌دار بی‌چرخه: "
            "W(i,j) متناهی یال i به j با آن وزن است (صفر و منفی هم یال "
            "واقعی‌اند) و Inf یعنی یالی نیست. بی‌مبدأ و مقصد، بلندترین "
            "مسیر کل گراف برمی‌گردد. چرخه خطاست و چرخه نام برده می‌شود.\n"
            "مثال: [dist, path] = daglongestpath([inf 3 1; inf inf 2; inf inf inf])",
            (-1, 3), cat),
        "isdag": (
            isdag,
            "[tf, cycle] = isdag(A)\n"
            "آیا گراف جهت‌دار A (A(i,j) ناصفر یعنی یال i به j) بی‌چرخه "
            "است؟ اگر نیست، cycle یک چرخهٔ صریح با گره آغازین تکرارشده "
            "در پایان است و اگر هست تهی است.\n"
            "مثال: [tf, cycle] = isdag([0 1 0; 0 0 1; 1 0 0])",
            (-1, 2), cat),
        "reachability": (
            reachability,
            "[R, info] = reachability(A)\n"
            "بستار تراگذری گراف جهت‌دار A: R(i,j) درست است اگر مسیری از "
            "i به j باشد (قطر همیشه درست است). info شمار جفت‌های "
            "دسترس‌پذیر و قویاً همبند بودن کل گراف را دارد.\n"
            "مثال: [R, info] = reachability([0 1 0; 0 0 1; 0 0 0])",
            (-1, 2), cat),
    }
