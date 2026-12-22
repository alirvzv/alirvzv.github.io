"""Phase 612: sankey -- flow-conservation layout for Sankey diagrams.

Nodes are layered by longest path in the DAG (cycles are an error),
ordered within layers by barycentre sweeps to reduce link
crossings, and given stacked y-extents proportional to throughput
(max of inflow/outflow) with padding; each link gets its width and
source/target centre heights.  Node balances expose any flow that
is created or destroyed mid-diagram.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "گرافیک و نمودار داده‌ای"
    OPTS = ["Padding", "Sweeps"]

    def vec(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"sankey: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"sankey: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or min(a.shape) != 1:
            raise EvalError(f"sankey: {what} بردار ناتهی است")
        return a.ravel()

    def sankey(it, a):
        if len(a) < 3:
            raise EvalError("sankey: [links, info] = "
                            "sankey(source, target, value)")
        src = vec(a[0], "source")
        tgt = vec(a[1], "target")
        val = vec(a[2], "value")
        opts = H["name_value"]("sankey", list(a[3:]), OPTS)
        if not (src.size == tgt.size == val.size):
            raise EvalError("sankey: source و target و value هم‌طول‌اند")
        if src.size > 10000:
            raise EvalError("sankey: حداکثر 10000 پیوند")
        if np.any(val <= 0) or not np.all(np.isfinite(val)):
            raise EvalError("sankey: value مثبت و متناهی است")
        if np.any(src != np.round(src)) or np.any(tgt != np.round(tgt)) \
                or np.any(src < 1) or np.any(tgt < 1):
            raise EvalError("sankey: شناسهٔ گره‌ها عدد صحیح مثبت است")
        if np.any(src == tgt):
            raise EvalError("sankey: خودحلقه مجاز نیست")
        # Merge duplicate links.
        merged = {}
        for s, t, v in zip(src, tgt, val):
            merged[(int(s), int(t))] = merged.get((int(s), int(t)), 0) + v
        links_list = sorted(merged.items())
        nodes = sorted({s for s, _ in merged} | {t for _, t in merged})
        if len(nodes) > 1000:
            raise EvalError("sankey: حداکثر 1000 گره")
        idx = {node: i for i, node in enumerate(nodes)}
        n = len(nodes)
        S = np.array([idx[s] for (s, _), _ in links_list])
        T = np.array([idx[t] for (_, t), _ in links_list])
        V = np.array([v for _, v in links_list], dtype=float)
        inflow = np.zeros(n)
        outflow = np.zeros(n)
        np.add.at(inflow, T, V)
        np.add.at(outflow, S, V)

        # Longest-path layering with cycle detection (Kahn).
        layer = np.zeros(n, dtype=int)
        indeg = np.zeros(n, dtype=int)
        children = [[] for _ in range(n)]
        parents = [[] for _ in range(n)]
        for s, t in zip(S, T):
            children[s].append(t)
            parents[t].append(s)
            indeg[t] += 1
        queue = [i for i in range(n) if indeg[i] == 0]
        seen = 0
        while queue:
            u = queue.pop(0)
            seen += 1
            for w in children[u]:
                layer[w] = max(layer[w], layer[u] + 1)
                indeg[w] -= 1
                if indeg[w] == 0:
                    queue.append(w)
        if seen < n:
            raise EvalError("sankey: گراف جریان چرخه دارد؛ سانکی DAG می‌خواهد")
        n_layers = int(layer.max()) + 1

        padding = float(H["scalar"](opts["Padding"])) \
            if "Padding" in opts else 0.02
        if not 0 <= padding < 0.5:
            raise EvalError("sankey: Padding میان 0 و 0.5 است")
        sweeps = int(H["scalar"](opts["Sweeps"])) if "Sweeps" in opts else 10
        if sweeps < 0 or sweeps > 100:
            raise EvalError("sankey: Sweeps میان 0 و 100 است")

        throughput = np.maximum(inflow, outflow)
        order = {L: [i for i in range(n) if layer[i] == L]
                 for L in range(n_layers)}

        def crossings():
            pos = np.zeros(n)
            for L in range(n_layers):
                for rank, node in enumerate(order[L]):
                    pos[node] = rank
            count = 0
            for i in range(len(S)):
                for j in range(i + 1, len(S)):
                    if layer[S[i]] == layer[S[j]] \
                            and layer[T[i]] == layer[T[j]] \
                            and S[i] != S[j] and T[i] != T[j]:
                        if (pos[S[i]] - pos[S[j]]) \
                                * (pos[T[i]] - pos[T[j]]) < 0:
                            count += 1
            return count

        crossings_before = crossings()
        for _ in range(sweeps):
            for L in range(1, n_layers):
                pos = {node: r for r, node in enumerate(order[L - 1])}
                def bary(node, pos=pos):
                    ps = [pos[p] for p in parents[node] if p in pos]
                    return float(np.mean(ps)) if ps else 0.0
                order[L].sort(key=bary)
            for L in range(n_layers - 2, -1, -1):
                pos = {node: r for r, node in enumerate(order[L + 1])}
                def bary2(node, pos=pos):
                    cs = [pos[c] for c in children[node] if c in pos]
                    return float(np.mean(cs)) if cs else 0.0
                order[L].sort(key=bary2)
        crossings_after = crossings()

        # Stack nodes per layer in [0,1] with padding between them.
        y0 = np.zeros(n)
        y1 = np.zeros(n)
        rank_of = np.zeros(n, dtype=int)
        scale = {}
        for L in range(n_layers):
            members = order[L]
            total = throughput[members].sum()
            avail = 1.0 - padding * (len(members) - 1)
            scale[L] = avail / total if total > 0 else 0.0
            cursor = 1.0
            for rank, node in enumerate(members):
                rank_of[node] = rank
                h = throughput[node] * scale[L]
                y1[node] = cursor
                y0[node] = cursor - h
                cursor = y0[node] - padding

        # Link centre heights: stack outgoing at source top-down in
        # target-rank order, incoming likewise.
        src_cursor = y1.copy()
        tgt_cursor = y1.copy()
        link_rows = [None] * len(S)
        order_links = sorted(range(len(S)),
                             key=lambda i: (layer[S[i]], rank_of[S[i]],
                                            rank_of[T[i]]))
        src_centre = np.zeros(len(S))
        for i in order_links:
            h = V[i] * scale[layer[S[i]]]
            src_centre[i] = src_cursor[S[i]] - h / 2
            src_cursor[S[i]] -= h
        order_links_in = sorted(range(len(S)),
                                key=lambda i: (layer[T[i]], rank_of[T[i]],
                                               rank_of[S[i]]))
        tgt_centre = np.zeros(len(S))
        for i in order_links_in:
            h = V[i] * scale[layer[T[i]]]
            tgt_centre[i] = tgt_cursor[T[i]] - h / 2
            tgt_cursor[T[i]] -= h
        for i in range(len(S)):
            link_rows[i] = [nodes[S[i]], nodes[T[i]], V[i],
                            V[i] * scale[layer[S[i]]],
                            src_centre[i], tgt_centre[i]]
        links = np.array(link_rows, dtype=float)
        node_table = np.column_stack([
            np.array(nodes, dtype=float), layer, rank_of,
            layer / max(n_layers - 1, 1), y0, y1,
            inflow, outflow, inflow - outflow, throughput])
        num = lambda v: np.array([[float(v)]])
        fields = ["nodes", "nodeColumns", "linkColumns", "layers",
                  "totalFlow", "crossingsBefore", "crossingsAfter",
                  "maxImbalance"]
        info = H["StructArray"](fields, [[{
            "nodes": node_table,
            "nodeColumns": H["CellArray"]([[
                "node", "layer", "order", "x", "y0", "y1",
                "inflow", "outflow", "net", "throughput"]]),
            "linkColumns": H["CellArray"]([[
                "source", "target", "value", "width",
                "ySourceCentre", "yTargetCentre"]]),
            "layers": num(n_layers),
            "totalFlow": num(V.sum()),
            "crossingsBefore": num(crossings_before),
            "crossingsAfter": num(crossings_after),
            "maxImbalance": num(np.abs(inflow - outflow)[
                (inflow > 0) & (outflow > 0)].max()
                if np.any((inflow > 0) & (outflow > 0)) else 0.0),
        }]])
        return H["multi_out"](it, [links, info])

    return {"sankey": (
        sankey,
        "[links, info] = sankey(source, target, value)\n"
        "چیدمان نمودار سانکی: لایه‌بندی با بلندترین مسیر در DAG "
        "(چرخه خطاست)، مرتب‌سازی درون لایه با جاروب مرکزثقلی برای "
        "کاهش تقاطع پیوندها، و بازهٔ عمودی هر گره متناسب با گذردهی؛ "
        "links برابر [source target value width ySourceCentre "
        "yTargetCentre] و info.nodes تراز ورودی/خروجی هر گره را دارد "
        "تا نشت جریان آشکار شود.\n"
        "مثال: [links, info] = sankey([1 1 2 3], [2 3 4 4], "
        "[10 5 10 5])",
        (-1, 2), CAT)}
