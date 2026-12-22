"""Phase 193: minspantree (Prim, forest-aware) and toposort (Kahn,
with longest-path levels) on adjacency matrices."""
import heapq
from collections import deque


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _adj(name, v, symmetric):
        A = np.asarray(H["as_array"](v), dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
            raise EvalError(f"{name}: ماتریس مجاورت باید مربعی و ناتهی باشد")
        if np.isnan(A).any():
            raise EvalError(f"{name}: وزن NaN نمی‌شود؛ نبود یال یعنی 0 "
                            "یا Inf")
        if (A < 0).any():
            raise EvalError(f"{name}: وزن منفی نمی‌شود")
        if symmetric and not np.allclose(
                np.where(np.isinf(A), 0, A),
                np.where(np.isinf(A), 0, A).T, equal_nan=True):
            # an asymmetric entry pair is read as the smaller finite
            # weight only when the other side is absent (0/Inf)
            B = A.copy()
            for i in range(A.shape[0]):
                for j in range(A.shape[1]):
                    x, y = A[i, j], A[j, i]
                    fx = np.isfinite(x) and x > 0
                    fy = np.isfinite(y) and y > 0
                    if fx and fy and abs(x - y) > 1e-12:
                        raise EvalError(
                            f"{name}: مجاورت بی‌جهت باید متقارن باشد؛ "
                            f"A({i+1},{j+1}) و A({j+1},{i+1}) نابرابرند")
                    B[i, j] = B[j, i] = x if fx else y
            A = B
        return A

    def minspantree(it, a):
        if len(a) != 1:
            raise EvalError("minspantree: minspantree(A) با A ماتریس "
                            "مجاورت وزن‌دار بی‌جهت")
        A = _adj("minspantree", a[0], symmetric=True)
        n = A.shape[0]
        adj = [[] for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i != j and np.isfinite(A[i, j]) and A[i, j] > 0:
                    adj[i].append((A[i, j], j))
        in_tree = [False] * n
        edges = []            # (u, v, w) 0-based
        total = 0.0
        ncomp = 0
        for root in range(n):
            if in_tree[root]:
                continue
            ncomp += 1
            in_tree[root] = True
            pq = [(w, root, j) for w, j in adj[root]]
            heapq.heapify(pq)
            while pq:
                w, u, v = heapq.heappop(pq)
                if in_tree[v]:
                    continue
                in_tree[v] = True
                edges.append((u, v, w))
                total += w
                for w2, j in adj[v]:
                    if not in_tree[j]:
                        heapq.heappush(pq, (w2, v, j))
        T = np.zeros((n, n))
        for u, v, w in edges:
            T[u, v] = T[v, u] = w
        E = np.array([[u + 1, v + 1, w] for u, v, w in edges],
                     dtype=float) if edges else np.empty((0, 3))
        info = H["StructArray"](
            ["NumComponents", "NumEdges", "IsForest"],
            [[{"NumComponents": np.array([[float(ncomp)]]),
               "NumEdges": np.array([[float(len(edges))]]),
               "IsForest": H["logical_scalar"](ncomp > 1)}]])
        return H["multi_out"](it, [T, np.array([[total]]), E, info])

    def toposort(it, a):
        if len(a) != 1:
            raise EvalError("toposort: toposort(A) با A(i,j)~=0 یعنی "
                            "i پیش از j")
        A = _adj("toposort", a[0], symmetric=False)
        n = A.shape[0]
        succ = [[j for j in range(n) if j != i and A[i, j] > 0]
                for i in range(n)]
        if any(A[i, i] > 0 for i in range(n)):
            raise EvalError("toposort: حلقهٔ خودی (قطر ناصفر) چرخه است")
        indeg = [0] * n
        for i in range(n):
            for j in succ[i]:
                indeg[j] += 1
        # Kahn with smallest-index-first tie-break: deterministic
        ready = [i for i in range(n) if indeg[i] == 0]
        heapq.heapify(ready)
        level = [1] * n       # longest path (in nodes) ending here
        order = []
        while ready:
            u = heapq.heappop(ready)
            order.append(u)
            for v in succ[u]:
                level[v] = max(level[v], level[u] + 1)
                indeg[v] -= 1
                if indeg[v] == 0:
                    heapq.heappush(ready, v)
        if len(order) < n:
            stuck = [i + 1 for i in range(n) if indeg[i] > 0]
            raise EvalError(
                "toposort: گراف چرخه دارد و ترتیب توپولوژیک ندارد؛ "
                f"گره‌های گرفتار: {stuck}")
        return H["multi_out"](it, [
            np.array([[o + 1 for o in order]], dtype=float),
            np.array([[level[o] for o in order]], dtype=float)])

    cat = "جعبه‌ابزار مهندسی صنایع"
    return {
        "minspantree": (minspantree,
            "[T, total, edges, info] = minspantree(A)\n"
            "درخت پوشای کمینهٔ گراف بی‌جهت وزن‌دار A با الگوریتم پریم؛ A(i,j) وزن یال و 0 یا Inf یعنی نبود یال. T ماتریس مجاورت درخت، total مجموع وزن، edges سطرهای [u v w] و info ساختار NumComponents و NumEdges و IsForest است. گراف ناهمبند جنگل پوشای کمینه می‌دهد (هر مؤلفه درخت خودش) و IsForest درست می‌شود. مجاورت نامتقارنِ دوطرفه خطاست.\n"
            "مثال: [T, total] = minspantree([0 1 4; 1 0 2; 4 2 0])",
            (1, 4), cat),
        "toposort": (toposort,
            "[order, levels] = toposort(A)\n"
            "ترتیب توپولوژیک گراف جهت‌دار A (A(i,j) ناصفر یعنی i پیش از j) با الگوریتم کان و شکست تساوی به کوچک‌ترین شماره، پس خروجی قطعی است. levels(k) سطح گرهٔ kام ترتیب است: طول بلندترین مسیر منتهی به آن (1 یعنی بی‌پیش‌نیاز)، برای لایه‌بندی و زمان‌بندی موازی. چرخه خطاست و گره‌های گرفتار نام برده می‌شوند.\n"
            "مثال: [order, levels] = toposort([0 1 1 0; 0 0 0 1; 0 0 0 1; 0 0 0 0])",
            (1, 2), cat),
    }
