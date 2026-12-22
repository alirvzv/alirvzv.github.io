"""Phase 336: bridges, articulation points, biconnected components.

conncomp (phase 192) splits a graph into connected/strongly
connected components.  This phase finds the fragile points inside
one component -- the single edges (bridges) and vertices
(articulation points) whose removal disconnects the undirected
graph -- by one DFS lowlink pass (Tarjan), and the vertex-
biconnected components from the standard edge-stack algorithm.
These are the network-reliability questions: where does one failure
split the system?

[E, info] = bridges(A)              Mx2 1-based bridge edges
v = articulationpoints(A)           column of cut vertices
[comp, info] = biconnectedcomponents(A)   cell of node sets
"""
import sys


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    CellArray = H["CellArray"]
    StructArray = H["StructArray"]

    def adj(name, v):
        if H["text_of"](v) is not None:
            raise EvalError(f"{name}: ماتریس مجاورت باید عددی باشد، نه رشته")
        try:
            A = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: ماتریس مجاورت باید عددی باشد") from None
        if not isinstance(A, np.ndarray) or A.ndim != 2 \
                or A.shape[0] != A.shape[1] or A.shape[0] == 0:
            raise EvalError(f"{name}: ماتریس مجاورت باید مربعی و ناتهی باشد")
        if np.iscomplexobj(A):
            if np.any(A.imag != 0):
                raise EvalError(f"{name}: وزن‌ها باید حقیقی باشند")
            A = A.real
        A = np.asarray(A, dtype=float)
        if not np.all(np.isfinite(A)):
            raise EvalError(f"{name}: وزن‌های مجاورت باید متناهی باشند")
        # Undirected: an edge exists if either direction is nonzero;
        # weights and self-loops carry no connectivity meaning here.
        M = (A != 0) | (A.T != 0)
        np.fill_diagonal(M, False)
        n = len(A)
        return n, [[j for j in range(n) if M[i, j]] for i in range(n)]

    def analyse(name, v):
        n, adjl = adj(name, v)
        _old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(_old_limit, 4 * n + 100))
        disc = [-1] * n
        low = [0] * n
        parent = [-1] * n
        bridges = []
        articulation = [False] * n
        components = []          # list of edge lists
        edge_stack = []
        timer = [0]
        ncomp = [0]

        def dfs(u):
            disc[u] = low[u] = timer[0]
            timer[0] += 1
            children = 0
            for w in adjl[u]:
                if disc[w] == -1:
                    parent[w] = u
                    children += 1
                    edge_stack.append((u, w))
                    dfs(w)
                    low[u] = min(low[u], low[w])
                    if low[w] > disc[u]:
                        bridges.append((min(u, w), max(u, w)))
                    if parent[u] == -1 and children > 1:
                        articulation[u] = True
                    if parent[u] != -1 and low[w] >= disc[u]:
                        articulation[u] = True
                    if low[w] >= disc[u]:
                        # Pop one biconnected component.
                        comp_edges = []
                        while True:
                            e = edge_stack.pop()
                            comp_edges.append(e)
                            if e == (u, w) or e == (w, u):
                                break
                        components.append(comp_edges)
                elif w != parent[u] and disc[w] < disc[u]:
                    # Back edge to an ancestor, pushed once.
                    edge_stack.append((u, w))
                    low[u] = min(low[u], disc[w])
            return children

        for s in range(n):
            if disc[s] == -1:
                ncomp[0] += 1
                if not adjl[s]:
                    components.append([])   # isolated vertex
                    disc[s] = low[s] = timer[0]
                    timer[0] += 1
                else:
                    dfs(s)
        bridges.sort()
        sys.setrecursionlimit(_old_limit)
        return n, adjl, bridges, articulation, components, ncomp[0]

    def bridges_fn(it, a):
        if len(a) != 1:
            raise EvalError("bridges یک ورودی می‌خواهد: [E, info] = "
                            "bridges(A)")
        n, adjl, br, art, comps, ncomp = analyse("bridges", a[0])
        E = (np.array(br, dtype=float) + 1) if br else np.empty((0, 2))
        num = lambda x: np.array([[float(x)]])
        info = StructArray(
            ["NumNodes", "NumEdges", "NumBridges", "NumComponents",
             "IsTree"],
            [[{"NumNodes": num(n),
               "NumEdges": num(sum(len(x) for x in adjl) // 2),
               "NumBridges": num(len(br)),
               "NumComponents": num(ncomp),
               "IsTree": H["logical_scalar"](
                   ncomp == 1 and len(br) == max(0, n - 1))}]])
        return multi_out(it, [E, info])

    def articulation_fn(it, a):
        if len(a) != 1:
            raise EvalError("articulationpoints یک ورودی می‌خواهد: "
                            "v = articulationpoints(A)")
        n, adjl, br, art, comps, ncomp = analyse(
            "articulationpoints", a[0])
        v = [i + 1 for i in range(n) if art[i]]
        return np.array(v, dtype=float).reshape(-1, 1)

    def biconnected_fn(it, a):
        if len(a) != 1:
            raise EvalError("biconnectedcomponents یک ورودی می‌خواهد: "
                            "[comp, info] = biconnectedcomponents(A)")
        n, adjl, br, art, comps, ncomp = analyse(
            "biconnectedcomponents", a[0])
        cells = []
        node_sets = []
        seen_isolated = set()
        for edges in comps:
            if edges:
                nodes = sorted({x for e in edges for x in e})
            else:
                nodes = []
            node_sets.append(nodes)
        # Isolated vertices got empty edge lists; recover which.
        in_edges = {x for edges in comps for e in edges for x in e}
        isolated = [i for i in range(n) if i not in in_edges]
        fixed = []
        iso_iter = iter(isolated)
        for nodes in node_sets:
            if nodes:
                fixed.append(nodes)
            else:
                fixed.append([next(iso_iter)])
        fixed.sort(key=lambda s: (s[0], len(s), s))
        for nodes in fixed:
            cells.append([np.array([[x + 1 for x in nodes]], dtype=float)])
        num = lambda x: np.array([[float(x)]])
        nedges = sum(len(x) for x in adjl) // 2
        info = StructArray(
            ["NumComponents", "NumNodes", "NumEdges", "NumBridges",
             "IsBiconnected"],
            [[{"NumComponents": num(len(fixed)), "NumNodes": num(n),
               "NumEdges": num(nedges), "NumBridges": num(len(br)),
               "IsBiconnected": H["logical_scalar"](
                   len(fixed) == 1 and n > 2)}]])
        return multi_out(it, [CellArray(cells), info])

    cat = "گراف و بهینه‌سازی"
    return {
        "bridges": (
            bridges_fn,
            "[E, info] = bridges(A)\n"
            "پل‌های گراف بی‌جهت A: یال‌هایی که حذفشان گراف را جدا "
            "می‌کند؛ هر سطر E دو سر 1-مبنای یک پل است و info شمار "
            "یال و پل و مؤلفه و درخت بودن گراف را دارد. وزن و جهت "
            "مجاورت نادیده گرفته می‌شود.\n"
            "مثال: [E, info] = bridges([0 1 0 0; 1 0 1 0; 0 1 0 1; 0 0 1 0])",
            (-1, 2), cat),
        "articulationpoints": (
            articulation_fn,
            "v = articulationpoints(A)\n"
            "نقاط برش گراف بی‌جهت A: گره‌هایی که حذفشان (با یال‌هایشان) "
            "گراف را به مؤلفه‌های بیشتر می‌شکند؛ ستونی از اندیس‌های "
            "1-مبنا به ترتیب صعودی، تهی اگر هیچ‌کدام نباشد.\n"
            "مثال: v = articulationpoints([0 1 0; 1 0 1; 0 1 0])",
            (-1, 1), cat),
        "biconnectedcomponents": (
            biconnected_fn,
            "[comp, info] = biconnectedcomponents(A)\n"
            "مؤلفه‌های دوهمبند رأسی گراف بی‌جهت A: comp{i} مجموعهٔ "
            "گره‌های مؤلفهٔ i است؛ دو مؤلفه حداکثر در یک نقطهٔ برش "
            "مشترک‌اند و هر یال دقیقاً در یک مؤلفه است. "
            "info.IsBiconnected یعنی کل گراف یک مؤلفه است.\n"
            "مثال: [comp, info] = biconnectedcomponents([0 1 1 0; 1 0 1 1; 1 1 0 0; 0 1 0 0])",
            (-1, 2), cat),
    }
