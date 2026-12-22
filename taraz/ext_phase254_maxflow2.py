"""Phase 254: Edmonds-Karp max flow with min cut (maxflow2)."""

from collections import deque


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _node(v, what, n):
        if H["text_of"](v) is not None:
            raise EvalError(f"maxflow2: {what} باید شمارهٔ گره باشد، نه رشته")
        a = H["as_array"](v)
        if np.iscomplexobj(a) or np.asarray(a).size != 1:
            raise EvalError(f"maxflow2: {what} باید یک عدد اسکالر باشد")
        x = float(np.asarray(a, dtype=float).reshape(-1)[0])
        if not np.isfinite(x) or x != np.floor(x) or not 1 <= x <= n:
            raise EvalError(
                f"maxflow2: {what} باید عدد صحیح میان 1 و {n} باشد")
        return int(x) - 1

    def maxflow2(it, a):
        if len(a) != 3:
            raise EvalError(
                "maxflow2 سه ورودی می‌خواهد: "
                "[flow, F, cs, ct, info] = maxflow2(C, s, t)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("maxflow2: C باید ماتریس ظرفیت عددی باشد، نه رشته")
        C = H["as_array"](a[0])
        if np.iscomplexobj(C):
            if np.any(C.imag != 0):
                raise EvalError("maxflow2: C نباید مختلط باشد")
            C = C.real
        C = np.asarray(C, dtype=float)
        if C.ndim != 2 or C.shape[0] != C.shape[1] or C.size == 0:
            raise EvalError("maxflow2: C باید ماتریس مربعی ناتهی باشد")
        if not np.all(np.isfinite(C)):
            raise EvalError("maxflow2: ظرفیت‌ها باید متناهی باشند (نه Inf و نه NaN)")
        if np.any(C < 0):
            raise EvalError("maxflow2: ظرفیت منفی نمی‌شود")
        n = C.shape[0]
        s = _node(a[1], "گرهٔ مبدأ s", n)
        t = _node(a[2], "گرهٔ مقصد t", n)
        if s == t:
            raise EvalError("maxflow2: مبدأ و مقصد نباید یک گره باشند")
        # Residual graph as edge objects so antiparallel arcs stay exact:
        # each original arc gets a forward residual and a reverse residual.
        # edge = [to, residual_capacity, reverse_edge_index, orig_i, orig_j]
        graph = [[] for _ in range(n)]
        arcs = []

        def add_arc(i, j, cap):
            fwd = [j, cap, len(graph[j]), i, j]
            rev = [i, 0.0, len(graph[i]), -1, -1]
            graph[i].append(fwd)
            graph[j].append(rev)
            arcs.append(fwd)

        for i in range(n):
            for j in range(n):
                if i != j and C[i, j] > 0:
                    add_arc(i, j, float(C[i, j]))
        eps = 1e-12
        flow = 0.0
        augmentations = 0
        while True:
            # Edmonds-Karp: BFS shortest (fewest arcs) augmenting path.
            parent = [None] * n
            parent[s] = (-1, -1)
            queue = deque([s])
            while queue and parent[t] is None:
                u = queue.popleft()
                for ei, e in enumerate(graph[u]):
                    if e[1] > eps and parent[e[0]] is None:
                        parent[e[0]] = (u, ei)
                        queue.append(e[0])
            if parent[t] is None:
                break
            bottleneck = np.inf
            node = t
            while node != s:
                u, ei = parent[node]
                bottleneck = min(bottleneck, graph[u][ei][1])
                node = u
            node = t
            while node != s:
                u, ei = parent[node]
                e = graph[u][ei]
                e[1] -= bottleneck
                graph[node][e[2]][1] += bottleneck
                node = u
            flow += bottleneck
            augmentations += 1
        F = np.zeros((n, n))
        for e in arcs:
            i, j = e[3], e[4]
            F[i, j] = C[i, j] - e[1]
        # Min cut: nodes still reachable from s in the residual graph.
        seen = [False] * n
        seen[s] = True
        queue = deque([s])
        while queue:
            u = queue.popleft()
            for e in graph[u]:
                if e[1] > eps and not seen[e[0]]:
                    seen[e[0]] = True
                    queue.append(e[0])
        cs = [i + 1 for i in range(n) if seen[i]]
        ct = [i + 1 for i in range(n) if not seen[i]]
        cut_cap = float(sum(C[i - 1, j - 1] for i in cs for j in ct))
        info = H["StructArray"](
            ["augmentations", "cutCapacity", "nNodes"],
            [[{"augmentations": np.array([[float(augmentations)]]),
               "cutCapacity": np.array([[cut_cap]]),
               "nNodes": np.array([[float(n)]])}]])
        return H["multi_out"](it, [
            np.array([[flow]]), F,
            np.array([cs], dtype=float), np.array([ct], dtype=float),
            info])

    help_text = (
        "[flow, F, cs, ct, info] = maxflow2(C, s, t)\n"
        "جریان بیشینه با الگوریتم ادموندز–کارپ (مسیر افزایندهٔ کوتاه‌ترین "
        "با BFS در گراف پسماند): C(i,j) ظرفیت یال جهت‌دار i به j است و 0 "
        "یعنی یالی نیست؛ ظرفیت منفی یا Inf خطاست و یال‌های پادموازی "
        "(i به j و j به i هر دو) درست رسیدگی می‌شوند. flow ارزش جریان "
        "بیشینه از s به t، F ماتریس جریان بهینه با 0<=F<=C و پایستگی در "
        "گره‌های میانی، و cs/ct دو سوی برش کمینه‌اند که ظرفیت یال‌های cs "
        "به ct دقیقاً flow است. info ساختار augmentations/cutCapacity/"
        "nNodes است. بی‌مسیر یعنی flow صفر. خروجی تکی همان flow است.\n"
        "مثال: [flow, F, cs, ct] = maxflow2([0 3 2 0; 0 0 1 2; 0 0 0 3; 0 0 0 0], 1, 4)")
    return {"maxflow2": (maxflow2, help_text, (3, 5),
                         "جعبه‌ابزار مهندسی صنایع")}
