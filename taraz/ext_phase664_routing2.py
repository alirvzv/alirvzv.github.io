"""Phase 664: roadroute -- road-network routing.

Dijkstra (or A* when node coordinates are given, with an admissible
scaled haversine heuristic) over a road graph whose edges carry
length and speed, optimising shortest distance or fastest time.
Yen's algorithm returns K loopless alternative routes.  Edges can be
closed with 'Avoid' (edge row indices) and the graph can be directed.
"""
import heapq
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "گراف و بهینه‌سازی"
    OPTS = ["Nodes", "Mode", "Directed", "K", "Avoid", "DefaultSpeed"]

    def truthy(v):
        if isinstance(v, str):
            return v.strip().lower() in ("true", "1", "yes")
        return bool(np.asarray(H["as_array"](v)).ravel()[0])

    def roadroute(it, a):
        if len(a) < 3:
            raise EvalError("roadroute: [path, info] = roadroute(edges, "
                            "source, target, 'Mode', 'fastest')")
        ea = H["as_array"](a[0])
        if isinstance(ea, str):
            raise EvalError("roadroute: edges ماتریس عددی است")
        ea = np.asarray(ea, dtype=float)
        if ea.ndim != 2 or ea.shape[1] not in (3, 4) or ea.shape[0] == 0 \
                or ea.shape[0] > 200000 or not np.all(np.isfinite(ea)):
            raise EvalError("roadroute: edges ماتریس Mx3 [u v km] یا "
                            "Mx4 [u v km kmh] متناهی است")
        opts = H["name_value"]("roadroute", list(a[3:]), OPTS)
        mode = H["text_of"](opts["Mode"]) if "Mode" in opts else "fastest"
        if mode is None or mode.strip().lower() not in ("fastest",
                                                        "shortest"):
            raise EvalError("roadroute: Mode یا 'fastest' است یا "
                            "'shortest'")
        mode = mode.strip().lower()
        directed = truthy(opts["Directed"]) if "Directed" in opts else False
        default_speed = float(H["scalar"](opts["DefaultSpeed"])) \
            if "DefaultSpeed" in opts else 50.0
        if default_speed <= 0:
            raise EvalError("roadroute: DefaultSpeed مثبت است")
        kf = float(H["scalar"](opts["K"])) if "K" in opts else 1.0
        if kf != int(kf) or not 1 <= kf <= 10:
            raise EvalError("roadroute: K صحیح میان 1 و 10 است")
        K = int(kf)

        u = ea[:, 0]
        v = ea[:, 1]
        length = ea[:, 2]
        speed = ea[:, 3] if ea.shape[1] == 4 \
            else np.full(ea.shape[0], default_speed)
        if np.any(u != np.round(u)) or np.any(v != np.round(v)) \
                or np.any(u < 1) or np.any(v < 1):
            raise EvalError("roadroute: شمارهٔ گره‌ها صحیح مثبت است")
        if np.any(u == v):
            raise EvalError("roadroute: یال حلقه‌ای (u برابر v) نیست")
        if np.any(length <= 0) or np.any(speed <= 0):
            raise EvalError("roadroute: طول و سرعت یال‌ها مثبت‌اند")
        n_nodes = int(max(u.max(), v.max()))

        nodes = None
        if "Nodes" in opts:
            na = H["as_array"](opts["Nodes"])
            if isinstance(na, str):
                raise EvalError("roadroute: Nodes ماتریس عددی است")
            na = np.asarray(na, dtype=float)
            if na.ndim != 2 or na.shape[1] != 2 \
                    or not np.all(np.isfinite(na)):
                raise EvalError("roadroute: Nodes ماتریس Nx2 [lat lon] "
                                "است")
            if np.any((na[:, 0] < -90) | (na[:, 0] > 90)) \
                    or np.any((na[:, 1] < -180) | (na[:, 1] > 180)):
                raise EvalError("roadroute: مختصات Nodes بیرون بازهٔ "
                                "جغرافیایی است")
            nodes = na
            n_nodes = max(n_nodes, na.shape[0])

        def node_id(val, what):
            f = float(H["scalar"](val))
            if f != int(f) or not 1 <= f <= n_nodes:
                raise EvalError(f"roadroute: {what} شمارهٔ گرهٔ معتبر "
                                f"میان 1 و {n_nodes} است")
            return int(f)

        source = node_id(a[1], "source")
        target = node_id(a[2], "target")

        avoid = set()
        if "Avoid" in opts:
            av = np.asarray(H["as_array"](opts["Avoid"]),
                            dtype=float).ravel()
            if np.any(av != np.round(av)) or np.any(av < 1) \
                    or np.any(av > ea.shape[0]):
                raise EvalError("roadroute: Avoid شمارهٔ سطر یال‌های "
                                "بسته است")
            avoid = set(int(x) - 1 for x in av)

        # Arc list: (to, edge_index, cost, length, time_h)
        adj = [[] for _ in range(n_nodes + 1)]
        for i in range(ea.shape[0]):
            if i in avoid:
                continue
            ui, vi = int(u[i]), int(v[i])
            t_h = length[i] / speed[i]
            cost = t_h if mode == "fastest" else length[i]
            adj[ui].append((vi, i, cost, length[i], t_h))
            if not directed:
                adj[vi].append((ui, i, cost, length[i], t_h))

        # Admissible A* heuristic scale from edge geometry.
        heur = None
        if nodes is not None and nodes.shape[0] >= n_nodes:
            def hav(i, j):
                p1 = math.radians(nodes[i - 1, 0])
                p2 = math.radians(nodes[j - 1, 0])
                dp = p2 - p1
                dl = math.radians(nodes[j - 1, 1] - nodes[i - 1, 1])
                h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) \
                    * math.sin(dl / 2) ** 2
                return 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(h)))
            ratios = [length[i] / hav(int(u[i]), int(v[i]))
                      for i in range(ea.shape[0])
                      if hav(int(u[i]), int(v[i])) > 1e-9]
            scale = min([1.0] + ratios) if ratios else 1.0
            vmax = float(speed.max())
            heur = [0.0] * (n_nodes + 1)
            for i in range(1, n_nodes + 1):
                d = scale * hav(i, target)
                heur[i] = d / vmax if mode == "fastest" else d

        def dijkstra(start, goal, banned_nodes, banned_arcs):
            dist = {start: 0.0}
            prev = {}
            pq = [(heur[start] if heur else 0.0, 0.0, start)]
            visited = 0
            while pq:
                _, d, node = heapq.heappop(pq)
                if d > dist.get(node, math.inf) + 1e-12:
                    continue
                visited += 1
                if node == goal:
                    break
                for (to, ei, cost, ln, th) in adj[node]:
                    if to in banned_nodes \
                            or (node, to, ei) in banned_arcs:
                        continue
                    nd = d + cost
                    if nd < dist.get(to, math.inf) - 1e-12:
                        dist[to] = nd
                        prev[to] = (node, ei)
                        heapq.heappush(
                            pq, (nd + (heur[to] if heur else 0.0), nd, to))
            if goal not in dist:
                return None, math.inf, visited
            path = [goal]
            edges_used = []
            while path[-1] != start:
                pnode, ei = prev[path[-1]]
                edges_used.append(ei)
                path.append(pnode)
            path.reverse()
            edges_used.reverse()
            return (path, edges_used), dist[goal], visited

        def path_stats(path, edges_used):
            d_km = float(sum(length[i] for i in edges_used))
            t_min = float(sum(length[i] / speed[i]
                              for i in edges_used) * 60.0)
            cost = t_min / 60.0 if mode == "fastest" else d_km
            return cost, d_km, t_min

        if source == target:
            results = [([source], [])]
            visited_total = 1
        else:
            first, _, visited_total = dijkstra(source, target, set(), set())
            if first is None:
                raise EvalError("roadroute: مسیری از مبدأ به مقصد در "
                                "شبکه نیست")
            results = [first]
            candidates = []
            seen = {tuple(first[0])}
            while len(results) < K:
                prev_path, prev_edges = results[-1]
                for spur_idx in range(len(prev_path) - 1):
                    root = prev_path[:spur_idx + 1]
                    spur = root[-1]
                    banned_arcs = set()
                    for (p, e) in results:
                        if len(p) > spur_idx + 1 \
                                and p[:spur_idx + 1] == root:
                            banned_arcs.add((p[spur_idx],
                                             p[spur_idx + 1],
                                             e[spur_idx]))
                    banned_nodes = set(root[:-1])
                    spur_res, _, vis = dijkstra(spur, target,
                                                banned_nodes, banned_arcs)
                    visited_total += vis
                    if spur_res is None:
                        continue
                    total_path = root[:-1] + spur_res[0]
                    if tuple(total_path) in seen:
                        continue
                    total_edges = prev_edges[:spur_idx] + spur_res[1]
                    # Root edges must match this root, not prev path's
                    # when several results share the root: recompute by
                    # keeping prev_edges only if root equals its prefix
                    # (it does by construction).
                    cost, _, _ = path_stats(total_path, total_edges)
                    heapq.heappush(candidates,
                                   (cost, tuple(total_path), total_edges))
                    seen.add(tuple(total_path))
                if not candidates:
                    break
                _, pth, edg = heapq.heappop(candidates)
                results.append((list(pth), list(edg)))

        path, edges_used = results[0]
        cost, d_km, t_min = path_stats(path, edges_used)
        legs = np.zeros((len(edges_used), 6))
        cum = 0.0
        for r, ei in enumerate(edges_used):
            cum += length[ei]
            legs[r] = [path[r], path[r + 1], length[ei], speed[ei],
                       length[ei] / speed[ei] * 60.0, cum]
        alt_paths = [np.array(p, dtype=float).reshape(1, -1)
                      for p, _ in results]
        alt_stats = [path_stats(p, e) for p, e in results]

        def num(val):
            return np.array([[float(val)]])

        fields = ["mode", "algorithm", "distanceKm", "timeMin", "cost",
                  "pathNodes", "legs", "altPaths", "altDistancesKm",
                  "altTimesMin", "visitedNodes", "nNodes", "nEdges"]
        row = {
            "mode": mode,
            "algorithm": "A*" if heur else "Dijkstra",
            "distanceKm": num(d_km),
            "timeMin": num(t_min),
            "cost": num(cost),
            "pathNodes": np.array(path, dtype=float).reshape(1, -1),
            "legs": legs,
            "altPaths": H["CellArray"]([alt_paths]),
            "altDistancesKm": np.array(
                [s[1] for s in alt_stats]).reshape(1, -1),
            "altTimesMin": np.array(
                [s[2] for s in alt_stats]).reshape(1, -1),
            "visitedNodes": num(visited_total),
            "nNodes": num(n_nodes),
            "nEdges": num(ea.shape[0] - len(avoid)),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](
            it, [np.array(path, dtype=float).reshape(1, -1), info])

    return {"roadroute": (
        roadroute,
        "[path, info] = roadroute(edges, source, target, 'Mode', "
        "'fastest', 'K', 3)\n"
        "مسیریابی شبکهٔ جاده‌ای: edges ماتریس [u v طولKm سرعتKmh] "
        "(سرعت اختیاری، پیش‌فرض DefaultSpeed=50) و مسیر بهینهٔ سریع‌ترین "
        "زمان یا کوتاه‌ترین مسافت با دایکسترا، و با 'Nodes' مختصات "
        "[lat lon] گره‌ها با A* و هیوریستیک هاورساین پذیرفتنی. 'K' "
        "مسیر جایگزین بی‌حلقه با الگوریتم ین در info.altPaths، "
        "'Directed' گراف جهت‌دار و 'Avoid' شمارهٔ سطر یال‌های بسته "
        "است. info مسافت، زمان دقیقه، و جدول قطعه‌های مسیر را دارد.\n"
        "مثال: [path, info] = roadroute([1 2 10 50; 2 4 10 50; "
        "1 3 15 90; 3 4 15 90], 1, 4, 'K', 2)",
        (-1, 2), CAT)}
