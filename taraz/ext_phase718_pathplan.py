"""Phase 718: pathplan -- A* grid search and RRT motion planning.

[path, info] = pathplan(grid, start, goal) plans on an occupancy
grid (nonzero = obstacle) between 1-based [row col] cells with A*
(octile heuristic, diagonal moves that never cut obstacle corners).
opts Method 'rrt' runs a seeded rapidly-exploring random tree in the
continuous [row col] plane over the same grid, with goal bias and
segment collision checks; path rows are then continuous points from
start to goal.  No route gives an empty path and success=false.
info: cost (path length), expanded (A* nodes) or nodes (RRT tree),
success, method.
"""
import heapq
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, name, what):
        arr = H["as_array"](v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError(f"{name}: {what} ماتریس حقیقی است")
        return np.asarray(arr, dtype=float)

    def opts_of(a, idx, name, allowed):
        rest = a[idx:]
        if not rest:
            return {}
        if len(rest) == 1 and isinstance(rest[0], StructArray):
            if rest[0].size != 1:
                raise EvalError(f"{name}: opts ساختار اسکالر است")
            out = {}
            for k, v in rest[0].data[0][0].items():
                canon = next((c for c in allowed
                              if c.lower() == k.lower()), None)
                if canon is None:
                    raise EvalError(f"{name}: گزینهٔ ناشناخته: {k}")
                out[canon] = v
            return out
        return H["name_value"](name, rest, allowed)

    def pathplan(it, a):
        name = "pathplan"
        if len(a) < 3:
            raise EvalError(
                "pathplan سه ورودی می‌خواهد: "
                "[path, info] = pathplan(grid, start, goal)")
        grid = mat(a[0], name, "grid")
        if grid.ndim != 2 or grid.size == 0 or grid.size > 4_000_000:
            raise EvalError("pathplan: grid ماتریس اشغال دوبعدی است")
        rows, cols = grid.shape
        occ = grid != 0
        start = mat(a[1], name, "start").ravel()
        goal = mat(a[2], name, "goal").ravel()
        if len(start) != 2 or len(goal) != 2 \
                or not np.all(np.isfinite(start)) \
                or not np.all(np.isfinite(goal)):
            raise EvalError("pathplan: start و goal بردار [سطر ستون] اند")
        opts = opts_of(a, 3, name,
                       ["Method", "Diagonal", "Seed", "MaxIter",
                        "StepSize", "GoalBias"])
        method = "astar"
        if "Method" in opts:
            t = H["text_of"](opts["Method"])
            if t is None or t.strip().lower() not in ("astar", "rrt"):
                raise EvalError(
                    "pathplan: Method یکی از 'astar' و 'rrt' است")
            method = t.strip().lower()
        diagonal = True
        if "Diagonal" in opts:
            diagonal = bool(H["scalar"](opts["Diagonal"]))
        seed = 0
        max_iter = 20000
        step_size = 1.0
        goal_bias = 0.1
        for key, lo, hi, integer in (("Seed", 0, 2 ** 31 - 1, True),
                                     ("MaxIter", 1, 2_000_000, True),
                                     ("StepSize", 1e-6, 1e6, False),
                                     ("GoalBias", 0.0, 1.0, False)):
            if key in opts:
                v = float(H["scalar"](opts[key]))
                if not math.isfinite(v) or not lo <= v <= hi \
                        or (integer and v != int(v)):
                    raise EvalError(
                        f"pathplan: {key} بیرون بازهٔ مجاز است")
                if key == "Seed":
                    seed = int(v)
                elif key == "MaxIter":
                    max_iter = int(v)
                elif key == "StepSize":
                    step_size = v
                else:
                    goal_bias = v

        def cell_free(r, c):
            return 1 <= r <= rows and 1 <= c <= cols \
                and not occ[r - 1, c - 1]

        if method == "astar":
            if not np.all(start == np.round(start)) \
                    or not np.all(goal == np.round(goal)):
                raise EvalError(
                    "pathplan: در astar مبدأ و مقصد خانه‌های صحیح‌اند")
            s = (int(start[0]), int(start[1]))
            g = (int(goal[0]), int(goal[1]))
            if not cell_free(*s) or not cell_free(*g):
                raise EvalError(
                    "pathplan: مبدأ و مقصد باید خانهٔ آزاد درون شبکه "
                    "باشند")
            moves = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0),
                     (0, 1, 1.0)]
            if diagonal:
                moves += [(-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
                          (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]

            def heuristic(r, c):
                dr, dc = abs(r - g[0]), abs(c - g[1])
                if diagonal:
                    return max(dr, dc) + (math.sqrt(2) - 1) * min(dr, dc)
                return dr + dc

            open_heap = [(heuristic(*s), 0.0, s)]
            came = {s: None}
            gscore = {s: 0.0}
            expanded = 0
            found = False
            while open_heap:
                _, gc, cur = heapq.heappop(open_heap)
                if gc > gscore.get(cur, math.inf):
                    continue
                expanded += 1
                if cur == g:
                    found = True
                    break
                for dr, dc, w in moves:
                    nr, nc = cur[0] + dr, cur[1] + dc
                    if not cell_free(nr, nc):
                        continue
                    if dr and dc and (not cell_free(cur[0] + dr, cur[1])
                                      or not cell_free(cur[0],
                                                       cur[1] + dc)):
                        continue  # never cut an obstacle corner
                    ng = gc + w
                    if ng < gscore.get((nr, nc), math.inf):
                        gscore[(nr, nc)] = ng
                        came[(nr, nc)] = cur
                        heapq.heappush(
                            open_heap,
                            (ng + heuristic(nr, nc), ng, (nr, nc)))
            if found:
                cells = []
                cur = g
                while cur is not None:
                    cells.append(cur)
                    cur = came[cur]
                path = np.array(cells[::-1], dtype=float)
                cost = gscore[g]
            else:
                path = np.zeros((0, 2))
                cost = math.inf
            extra = ("expanded", expanded)
        else:
            def point_free(p):
                r = int(math.floor(p[0] + 0.5))
                c = int(math.floor(p[1] + 0.5))
                return cell_free(r, c)

            def segment_free(p, q):
                dist = float(np.linalg.norm(q - p))
                steps = max(1, int(math.ceil(dist / 0.1)))
                for k in range(steps + 1):
                    if not point_free(p + (q - p) * (k / steps)):
                        return False
                return True

            if not point_free(start) or not point_free(goal):
                raise EvalError(
                    "pathplan: مبدأ و مقصد باید در خانهٔ آزاد باشند")
            rng = np.random.default_rng(seed)
            nodes = [start.copy()]
            parent = [-1]
            goal_idx = None
            for _ in range(max_iter):
                if rng.random() < goal_bias:
                    sample = goal.copy()
                else:
                    sample = np.array([
                        rng.uniform(1, rows), rng.uniform(1, cols)])
                arr = np.array(nodes)
                near = int(np.argmin(np.sum((arr - sample) ** 2,
                                            axis=1)))
                delta = sample - nodes[near]
                dist = float(np.linalg.norm(delta))
                if dist < 1e-12:
                    continue
                new = nodes[near] + delta * min(1.0, step_size / dist)
                if not segment_free(nodes[near], new):
                    continue
                nodes.append(new)
                parent.append(near)
                if np.linalg.norm(goal - new) <= step_size \
                        and segment_free(new, goal):
                    nodes.append(goal.copy())
                    parent.append(len(nodes) - 2)
                    goal_idx = len(nodes) - 1
                    break
            if goal_idx is not None:
                chain = []
                cur = goal_idx
                while cur != -1:
                    chain.append(nodes[cur])
                    cur = parent[cur]
                path = np.array(chain[::-1])
                cost = float(np.sum(np.linalg.norm(
                    np.diff(path, axis=0), axis=1)))
                found = True
            else:
                path = np.zeros((0, 2))
                cost = math.inf
                found = False
            extra = ("nodes", len(nodes))

        fields = ["success", "cost", extra[0], "method"]
        row = {"success": H["logical_scalar"](found),
               "cost": num(cost), extra[0]: num(extra[1]),
               "method": method}
        return multi_out(it, [path, StructArray(fields, [[row]])])

    return {"pathplan": (
        pathplan,
        "[path, info] = pathplan(grid, start, goal)\n"
        "برنامه‌ریزی مسیر روی شبکهٔ اشغال (ناصفر یعنی مانع) میان "
        "خانه‌های [سطر ستون] با اندیس از ۱: روش پیش‌فرض A* با حرکت "
        "قطری بی‌برش گوشهٔ مانع و هزینهٔ بهینه است؛ گزینهٔ Method "
        "برابر 'rrt' درخت تصادفی سریع‌گستر با Seed قطعی در صفحهٔ "
        "پیوسته می‌سازد. مسیر ناشدنی path تهی و success نادرست "
        "می‌دهد و info هزینه و شمار گره‌های گسترش‌یافته را دارد.\n"
        "مثال: [path, info] = pathplan(zeros(5), [1 1], [5 5])",
        (-1, 2), "رباتیک")}
