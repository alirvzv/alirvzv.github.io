"""Phase 811: hardycross -- water network flows by Hardy-Cross.

hardycross(pipes, demands, source): pipe rows are
[from to length_m diameter_m HazenWilliamsC], demands the nodal
consumption in m3/s (positive = consumption, negative = supply,
summing to zero).  Head loss follows Hazen-Williams,
hf = 10.67 L |Q|^0.852 Q / (C^1.852 d^4.87).  Fundamental cycles
come from a spanning tree; initial flows satisfy continuity
exactly (chord flows zero, tree flows from subtree demands) and
loop corrections dQ = -sum(hf) / sum(1.852 K |Q|^0.852) iterate
to a loop head residual below 1e-9 m.  source = [node head]
anchors node heads (default node 1 at head 0).
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def hardycross(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "hardycross دو یا سه ورودی می‌خواهد: [Q, info] = "
                "hardycross(pipes, demands, source)")
        try:
            pipes = np.asarray(H["as_array"](a[0]), dtype=float)
            demands = np.asarray(H["as_array"](a[1]), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError("hardycross: ورودی‌ها عددی‌اند") \
                from None
        if pipes.ndim != 2 or pipes.shape[1] != 5 \
                or pipes.shape[0] == 0 \
                or not np.all(np.isfinite(pipes)):
            raise EvalError(
                "hardycross: pipes ماتریس ۵ ستونی [از به طول m "
                "قطر m ضریب C] است")
        if demands.size == 0 or min(demands.shape) != 1 \
                or not np.all(np.isfinite(demands)):
            raise EvalError("hardycross: demands بردار مصرف هر "
                            "گره m3/s است (منفی یعنی تغذیه)")
        demands = demands.ravel()
        nnode = len(demands)
        npipes = pipes.shape[0]
        if nnode > 500 or npipes > 2000:
            raise EvalError("hardycross: شبکه بیش از ۵۰۰ گره "
                            "پذیرفته نیست")
        if abs(demands.sum()) > 1e-9 * max(1.0,
                                           np.abs(demands).sum()):
            raise EvalError(
                "hardycross: مجموع تقاضاها باید صفر باشد "
                "(مصرف مثبت، تغذیه منفی)")
        ends = pipes[:, :2]
        if not np.all(ends == np.round(ends)) \
                or ends.min() < 1 or ends.max() > nnode \
                or np.any(ends[:, 0] == ends[:, 1]):
            raise EvalError("hardycross: شمارهٔ گره‌های لوله "
                            "نادرست است")
        if np.any(pipes[:, 2] <= 0) or np.any(pipes[:, 3] <= 0) \
                or np.any(pipes[:, 4] <= 0):
            raise EvalError("hardycross: طول و قطر و ضریب C "
                            "مثبت‌اند")
        source_node, source_head = 0, 0.0
        if len(a) == 3:
            try:
                src = np.asarray(H["as_array"](a[2]), dtype=float)
            except (EvalError, TypeError, ValueError):
                raise EvalError("hardycross: source بردار عددی "
                                "است") from None
            if src.size != 2 or min(src.shape) != 1 \
                    or not np.all(np.isfinite(src)) \
                    or src.ravel()[0] != int(src.ravel()[0]) \
                    or not 1 <= src.ravel()[0] <= nnode:
                raise EvalError(
                    "hardycross: source یعنی [شمارهٔ گره، هد m]")
            source_node = int(src.ravel()[0]) - 1
            source_head = float(src.ravel()[1])
        resist = (10.67 * pipes[:, 2]
                  / (pipes[:, 4] ** 1.852
                     * pipes[:, 3] ** 4.87))
        adj = [[] for _ in range(nnode)]
        for i, (f, t) in enumerate(ends.astype(int)):
            adj[f - 1].append((t - 1, i))
            adj[t - 1].append((f - 1, i))
        # Spanning tree by BFS from node 1.
        parent = [-1] * nnode
        parent_pipe = [-1] * nnode
        order = [0]
        parent[0] = 0
        for u in order:
            for w, i in adj[u]:
                if parent[w] == -1:
                    parent[w] = u
                    parent_pipe[w] = i
                    order.append(w)
        if len(order) != nnode:
            raise EvalError("hardycross: شبکه گسسته است")
        tree_pipes = set(parent_pipe[1:])
        # Initial flows: subtree demands down the tree.
        subtree = demands.copy()
        flows = np.zeros(npipes)
        for u in reversed(order[1:]):
            i = parent_pipe[u]
            f, t = int(ends[i, 0]) - 1, int(ends[i, 1]) - 1
            # Flow parent -> u equals subtree demand of u.
            flows[i] = subtree[u] if (f == parent[u] and t == u) \
                else -subtree[u]
            subtree[parent[u]] += subtree[u]

        def tree_path(u, w):
            # Pipe indices with traversal signs from u up to w.
            path_u, path_w = [], []
            seen = {}
            x = u
            while True:
                seen[x] = len(path_u)
                if x == 0:
                    break
                path_u.append(x)
                x = parent[x]
            y = w
            while y not in seen:
                path_w.append(y)
                y = parent[y]
            lca = y
            steps = []
            for node in path_u[:seen[lca]]:
                i = parent_pipe[node]
                f, t = int(ends[i, 0]) - 1, int(ends[i, 1]) - 1
                # Traversing node -> parent.
                steps.append((i, 1 if (f == node
                                       and t == parent[node])
                              else -1))
            for node in reversed(path_w):
                i = parent_pipe[node]
                f, t = int(ends[i, 0]) - 1, int(ends[i, 1]) - 1
                # Traversing parent -> node.
                steps.append((i, 1 if (f == parent[node]
                                       and t == node) else -1))
            return steps

        cycles = []
        for i, (f, t) in enumerate(ends.astype(int)):
            if i in tree_pipes:
                continue
            # Cycle: chord f->t then tree path t -> f.
            cycle = [(i, 1)] + tree_path(t - 1, f - 1)
            cycles.append(cycle)

        def head_loss(q):
            return resist * np.abs(q) ** 0.852 * q

        def pipe_loss(i):
            return resist[i] * abs(flows[i]) ** 0.852 * flows[i]

        iterations = 0
        max_residual = 0.0
        for iterations in range(1, 501):
            max_step = 0.0
            for cycle in cycles:
                residual = sum(sign * pipe_loss(i)
                               for i, sign in cycle)
                deriv = sum(1.852 * resist[i]
                            * abs(flows[i]) ** 0.852
                            for i, _sign in cycle)
                if deriv == 0:
                    continue
                step = -residual / deriv
                for i, sign in cycle:
                    flows[i] += sign * step
                max_step = max(max_step, abs(step))
            max_residual = 0.0
            for cycle in cycles:
                residual = sum(sign * pipe_loss(i)
                               for i, sign in cycle)
                max_residual = max(max_residual, abs(residual))
            if max_residual < 1e-9 and max_step < 1e-12:
                break
        else:
            raise EvalError("hardycross: در ۵۰۰ دور همگرا نشد")
        losses = head_loss(flows)
        heads = np.full(nnode, np.nan)
        heads[source_node] = source_head
        queue = [source_node]
        for u in queue:
            for w, i in adj[u]:
                if math.isnan(heads[w]):
                    f, t = int(ends[i, 0]) - 1, int(ends[i, 1]) - 1
                    # Head drops by hf along the pipe direction.
                    heads[w] = heads[u] - losses[i] \
                        if (f == u and t == w) \
                        else heads[u] + losses[i]
                    queue.append(w)
        velocity = np.abs(flows) / (math.pi
                                    * (pipes[:, 3] / 2) ** 2)
        row = {
            "headLoss": losses.reshape(1, -1),
            "nodeHeads": heads.reshape(1, -1),
            "iterations": num(iterations),
            "maxLoopResidual": num(max_residual),
            "velocities": velocity.reshape(1, -1),
            "loops": num(len(cycles)),
        }
        info = StructArray(list(row.keys()), [[row]])
        return multi_out(it, [flows.reshape(-1, 1), info])

    return {
        "hardycross": (
            hardycross,
            "[Q, info] = hardycross(pipes, demands, source)\n"
            "شبکهٔ آب با روش هاردی–کراس و افت هد هیزن–ویلیامز "
            "hf = 10.67 L |Q|^0.852 Q/(C^1.852 d^4.87): سطر pipes "
            "یعنی [از به طول m قطر m ضریب C] و demands مصرف هر گره "
            "m3/s است (مثبت مصرف، منفی تغذیه، مجموع صفر). حلقه‌های "
            "بنیادی از درخت پوشا می‌آیند، جریان آغازین پیوستگی را "
            "دقیق نگه می‌دارد و تصحیح حلقه تا ماندهٔ هد زیر 1e-9 m "
            "تکرار می‌شود. source اختیاری یعنی [گره هد] برای هد "
            "گره‌ها (پیش‌فرض گرهٔ ۱ با هد صفر). Q دبی هر لوله "
            "m3/s با علامت جهت لوله (ستونی) و info افت هد هر لوله، "
            "هد گره‌ها، سرعت‌ها، شمار حلقه و تکرار را می‌دهد.\n"
            "مثال: [Q, info] = hardycross([1 2 1000 0.3 130; "
            "1 2 1000 0.2 130], [-0.1 0.1])",
            (-1, 2), "انرژی و محیط‌زیست"),
    }
