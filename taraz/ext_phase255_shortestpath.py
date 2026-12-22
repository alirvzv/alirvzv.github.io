"""Phase 255: Dijkstra and Bellman-Ford shortest paths (shortestpath)."""

import heapq


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _node(v, what, n):
        a = H["as_array"](v)
        if np.iscomplexobj(a) or np.asarray(a).size != 1:
            raise EvalError(f"shortestpath: {what} باید یک عدد اسکالر باشد")
        x = float(np.asarray(a, dtype=float).reshape(-1)[0])
        if not np.isfinite(x) or x != np.floor(x) or not 1 <= x <= n:
            raise EvalError(
                f"shortestpath: {what} باید عدد صحیح میان 1 و {n} باشد")
        return int(x) - 1

    def shortestpath(it, a):
        if not 2 <= len(a) <= 4:
            raise EvalError(
                "shortestpath دو تا چهار ورودی می‌خواهد: "
                "[dist, path, pred, info] = shortestpath(W, s, t, method)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("shortestpath: W باید ماتریس وزن عددی باشد، نه رشته")
        W = H["as_array"](a[0])
        if np.iscomplexobj(W):
            if np.any(W.imag != 0):
                raise EvalError("shortestpath: W نباید مختلط باشد")
            W = W.real
        W = np.asarray(W, dtype=float)
        if W.ndim != 2 or W.shape[0] != W.shape[1] or W.size == 0:
            raise EvalError("shortestpath: W باید ماتریس مربعی ناتهی باشد")
        if np.any(np.isnan(W)):
            raise EvalError(
                "shortestpath: W نباید NaN داشته باشد؛ نبودن یال را با "
                "Inf نشان بده (وزن صفر یال واقعی است)")
        n = W.shape[0]
        s = _node(a[1], "گرهٔ مبدأ s", n)
        t = None
        method = "auto"
        for arg in a[2:]:
            text = H["text_of"](arg)
            if text is not None:
                method = text.strip().lower()
                if method not in ("auto", "dijkstra", "bellman"):
                    raise EvalError(
                        "shortestpath: روش یکی از 'auto' و 'dijkstra' و "
                        "'bellman' است")
            elif np.asarray(H["as_array"](arg)).size == 0:
                continue  # [] means: no target
            elif t is None:
                t = _node(arg, "گرهٔ مقصد t", n)
            else:
                raise EvalError(
                    "shortestpath: مقصد t فقط یک بار داده می‌شود")
        # Edge list; Inf means no arc, a finite 0 is a real zero-weight arc.
        # Self-loops stay in the list: a negative one is a negative cycle
        # (Bellman-Ford detects it when reachable), a nonnegative one is
        # inert for both algorithms.
        edges = [(i, j, float(W[i, j])) for i in range(n) for j in range(n)
                 if np.isfinite(W[i, j]) and (i != j or W[i, j] != 0)]
        has_negative = any(w < 0 for _, _, w in edges)
        if method == "auto":
            method = "bellman" if has_negative else "dijkstra"
        if method == "dijkstra" and has_negative:
            raise EvalError(
                "shortestpath: دایکسترا با وزن منفی درست نیست؛ "
                "روش 'bellman' را به کار ببر")
        dist = np.full(n, np.inf)
        pred = np.zeros(n, dtype=int)
        dist[s] = 0.0
        relaxations = 0
        if method == "dijkstra":
            adj = [[] for _ in range(n)]
            for i, j, w in edges:
                adj[i].append((j, w))
            heap = [(0.0, s)]
            done = [False] * n
            while heap:
                d, u = heapq.heappop(heap)
                if done[u]:
                    continue
                done[u] = True
                for j, w in adj[u]:
                    relaxations += 1
                    if d + w < dist[j] - 1e-12:
                        dist[j] = d + w
                        pred[j] = u + 1
                        heapq.heappush(heap, (dist[j], j))
        else:
            for _ in range(n - 1):
                changed = False
                for i, j, w in edges:
                    relaxations += 1
                    if np.isfinite(dist[i]) and dist[i] + w < dist[j] - 1e-12:
                        dist[j] = dist[i] + w
                        pred[j] = i + 1
                        changed = True
                if not changed:
                    break
            for i, j, w in edges:
                if np.isfinite(dist[i]) and dist[i] + w < dist[j] - 1e-12:
                    raise EvalError(
                        "shortestpath: چرخهٔ منفی دست‌یافتنی از مبدأ در "
                        "گراف هست و کوتاه‌ترین مسیر تعریف نمی‌شود")
        path = np.empty((1, 0))
        if t is not None and np.isfinite(dist[t]):
            seq = [t]
            while seq[-1] != s:
                p = int(pred[seq[-1]])
                if p == 0:  # cannot happen when dist[t] is finite
                    seq = []
                    break
                seq.append(p - 1)
            if seq:
                path = np.array([[i + 1 for i in reversed(seq)]],
                                dtype=float)
        info = H["StructArray"](
            ["method", "relaxations", "reachable"],
            [[{"method": method,
               "relaxations": np.array([[float(relaxations)]]),
               "reachable": np.array(
                   [[float(np.count_nonzero(np.isfinite(dist)))]])}]])
        return H["multi_out"](it, [
            dist.reshape(1, -1), path,
            pred.reshape(1, -1).astype(float), info])

    help_text = (
        "[dist, path, pred, info] = shortestpath(W, s, t, method)\n"
        "کوتاه‌ترین مسیر از مبدأ s: W(i,j) وزن یال جهت‌دار i به j است، Inf "
        "یعنی یالی نیست و وزن صفر یال واقعی است (NaN خطاست). method یکی از "
        "'auto' (پیش‌فرض: بی‌وزن منفی دایکسترا با هیپ، وگرنه بلمن–فورد)، "
        "'dijkstra' (با وزن منفی خطاست) و 'bellman' است؛ چرخهٔ منفی "
        "دست‌یافتنی از مبدأ خطاست. dist سطر فاصله‌ها از s است (Inf یعنی "
        "دست‌نیافتنی)، pred پیشین هر گره (0 برای s و دست‌نیافتنی)، path یک "
        "کوتاه‌ترین مسیر s تا t است ([] اگر t داده نشود یا دست‌نیافتنی "
        "باشد؛ t را می‌شود [] گذاشت و فقط روش داد) و info ساختار method/"
        "relaxations/reachable است. خروجی تکی همان dist است.\n"
        "مثال: [dist, path] = shortestpath([0 1 inf 4; inf 0 2 inf; inf inf 0 1; inf inf inf 0], 1, 4)")
    return {"shortestpath": (shortestpath, help_text, (-1, 4),
                             "جعبه‌ابزار مهندسی صنایع")}
