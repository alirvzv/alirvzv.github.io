"""Phase 256: Kruskal and Prim minimum spanning forest (mstkruskal)."""

import heapq


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def mstkruskal(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "mstkruskal یک یا دو ورودی می‌خواهد: "
                "[T, total, edges, ncomp, info] = mstkruskal(W, method)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("mstkruskal: W باید ماتریس وزن عددی باشد، نه رشته")
        W = H["as_array"](a[0])
        if np.iscomplexobj(W):
            if np.any(W.imag != 0):
                raise EvalError("mstkruskal: W نباید مختلط باشد")
            W = W.real
        W = np.asarray(W, dtype=float)
        if W.ndim != 2 or W.shape[0] != W.shape[1] or W.size == 0:
            raise EvalError("mstkruskal: W باید ماتریس مربعی ناتهی باشد")
        if np.any(np.isnan(W)):
            raise EvalError(
                "mstkruskal: W نباید NaN داشته باشد؛ نبودن یال را با "
                "Inf نشان بده (وزن صفر یال واقعی است)")
        method = "kruskal"
        if len(a) == 2:
            text = H["text_of"](a[1])
            if text is None or text.strip().lower() not in ("kruskal",
                                                            "prim"):
                raise EvalError(
                    "mstkruskal: روش یکی از 'kruskal' و 'prim' است")
            method = text.strip().lower()
        n = W.shape[0]
        if np.any(np.diag(W) < 0):
            raise EvalError("mstkruskal: وزن منفی نمی‌شود")
        # Undirected edge i<j: finite on either side is the weight; two
        # different finite weights are a contradiction, not a choice.
        edge_list = []
        for i in range(n):
            for j in range(i + 1, n):
                x, y = W[i, j], W[j, i]
                if np.isfinite(x) and np.isfinite(y):
                    if abs(x - y) > 1e-9 * max(1.0, abs(x), abs(y)):
                        raise EvalError(
                            f"mstkruskal: وزن یال {i + 1}-{j + 1} در دو سو "
                            f"نابرابر است ({x} در برابر {y})؛ گراف بی‌جهت "
                            "وزن متقارن می‌خواهد یا یک سو Inf")
                    w = float(x)
                elif np.isfinite(x):
                    w = float(x)
                elif np.isfinite(y):
                    w = float(y)
                else:
                    continue
                if w < 0:
                    raise EvalError("mstkruskal: وزن منفی نمی‌شود")
                edge_list.append((w, i, j))
        chosen = []
        if method == "kruskal":
            parent = list(range(n))

            def find(u):
                while parent[u] != u:
                    parent[u] = parent[parent[u]]
                    u = parent[u]
                return u

            for w, i, j in sorted(edge_list):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
                    chosen.append((i, j, w))
        else:
            adj = [[] for _ in range(n)]
            for w, i, j in edge_list:
                adj[i].append((w, j))
                adj[j].append((w, i))
            in_tree = [False] * n
            for start in range(n):
                if in_tree[start]:
                    continue
                in_tree[start] = True
                heap = [(w, start, j) for w, j in adj[start]]
                heapq.heapify(heap)
                while heap:
                    w, u, v = heapq.heappop(heap)
                    if in_tree[v]:
                        continue
                    in_tree[v] = True
                    chosen.append((min(u, v), max(u, v), w))
                    for w2, j in adj[v]:
                        if not in_tree[j]:
                            heapq.heappush(heap, (w2, v, j))
        ncomp = n - len(chosen)
        T = np.full((n, n), np.inf)
        np.fill_diagonal(T, 0.0)
        for i, j, w in chosen:
            T[i, j] = T[j, i] = w
        edges = np.array([[i + 1, j + 1, w] for i, j, w in chosen],
                         dtype=float) if chosen else np.empty((0, 3))
        total = float(sum(w for _, _, w in chosen))
        info = H["StructArray"](
            ["method", "nNodes", "nEdges"],
            [[{"method": method,
               "nNodes": np.array([[float(n)]]),
               "nEdges": np.array([[float(len(chosen))]])}]])
        return H["multi_out"](it, [
            T, np.array([[total]]), edges, np.array([[float(ncomp)]]),
            info])

    help_text = (
        "[T, total, edges, ncomp, info] = mstkruskal(W, method)\n"
        "درخت (جنگل) پوشای کمینهٔ گراف بی‌جهت: W(i,j) وزن یال i-j است، Inf "
        "یعنی یالی نیست و وزن صفر یال واقعی است؛ وزن یک سو می‌تواند Inf "
        "باشد ولی دو وزن متناهی نابرابر خطاست و وزن منفی هم خطاست. method "
        "یکی از 'kruskal' (پیش‌فرض: مرتب‌سازی یال‌ها با union-find) و 'prim' "
        "(رشد درخت با هیپ از هر مؤلفه) است و هر دو وزن کل یکسانی می‌دهند. "
        "T مجاورت متقارن جنگل (Inf یعنی یال درختی نیست و قطر صفر)، total "
        "وزن کل، edges سطرهای [i j w] یال‌های برگزیده و ncomp شمار "
        "مؤلفه‌هاست؛ گراف ناهمبند جنگل کمینه می‌دهد. info ساختار method/"
        "nNodes/nEdges است. خروجی تکی همان T است.\n"
        "مثال: [T, total, edges, ncomp] = mstkruskal([0 4 2 inf; 4 0 1 5; 2 1 0 8; inf 5 8 0])")
    return {"mstkruskal": (mstkruskal, help_text, (-1, 5),
                           "جعبه‌ابزار مهندسی صنایع")}
