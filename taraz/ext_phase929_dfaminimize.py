"""Phase 929: DFA minimization, Hopcroft (dfaminimize).

trans(i,s) is the next state (1-based) from state i on symbol
s, or 0 for missing.  Unreachable states are dropped, missing
transitions are completed through a single sink, and Hopcroft
partition refinement merges equivalent states.  The minimized
DFA is renumbered breadth-first from the start state; mapping
gives each original state's new number (0 = unreachable).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def matrix(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"dfaminimize: {name} عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"dfaminimize: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.size == 0:
            raise EvalError(f"dfaminimize: {name} ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"dfaminimize: {name} متناهی است")
        return arr

    def dfaminimize(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "dfaminimize دو یا سه ورودی می‌خواهد: [trans2, info] = "
                "dfaminimize(trans, accept, start)")
        trans = matrix(a[0], "trans")
        n, k = trans.shape
        if n > 2000 or k > 256:
            raise EvalError("dfaminimize: ابعاد بیش از اندازه است")
        if np.any(trans != np.floor(trans)) \
                or np.any(trans < 0) or np.any(trans > n):
            raise EvalError(
                "dfaminimize: trans شاخص یک‌مبنای حالت یا صفر "
                "(گذار گمشده) است")
        trans = trans.astype(int) - 1  # -1 = missing
        acc = matrix(a[1], "accept")
        if min(acc.shape) != 1 or acc.size != n:
            raise EvalError(
                "dfaminimize: accept برداری هم‌طول حالت‌هاست")
        acc = acc.ravel()
        if not np.all((acc == 0) | (acc == 1)):
            raise EvalError("dfaminimize: accept فقط ۰ و ۱ دارد")
        accept = [bool(v) for v in acc]
        start = 0
        if len(a) == 3:
            s = matrix(a[2], "start")
            if s.size != 1 or float(s.ravel()[0]) != int(
                    float(s.ravel()[0])):
                raise EvalError("dfaminimize: start عدد صحیح است")
            start = int(float(s.ravel()[0])) - 1
            if not 0 <= start < n:
                raise EvalError(
                    "dfaminimize: start شاخص یک‌مبنای حالت است")
        # Reachable states.
        reachable = [False] * n
        stack = [start]
        reachable[start] = True
        while stack:
            u = stack.pop()
            for s in range(k):
                v = trans[u, s]
                if v >= 0 and not reachable[v]:
                    reachable[v] = True
                    stack.append(v)
        states = [i for i in range(n) if reachable[i]]
        sink_added = any(trans[u, s] < 0 for u in states
                         for s in range(k))
        work_states = list(states)
        sink = None
        if sink_added:
            sink = n  # virtual index
            work_states.append(sink)

        def nxt(u, s):
            if u == sink:
                return sink
            v = trans[u, s]
            return sink if v < 0 else int(v)

        def is_accept(u):
            return accept[u] if u != sink else False

        # Hopcroft partition refinement.
        blocks = []
        acc_block = {u for u in work_states if is_accept(u)}
        non_block = {u for u in work_states if not is_accept(u)}
        if acc_block:
            blocks.append(acc_block)
        if non_block:
            blocks.append(non_block)
        worklist = list(range(len(blocks)))
        # Inverse transitions per symbol.
        inverse = [{u: [] for u in work_states} for _ in range(k)]
        for u in work_states:
            for s in range(k):
                inverse[s][nxt(u, s)].append(u)
        guard = 0
        while worklist:
            guard += 1
            if guard > 100000:
                raise EvalError(
                    "dfaminimize: پالایش افراز به سقف رسید")
            splitter = blocks[worklist.pop()]
            for s in range(k):
                pre = set()
                for u in splitter:
                    pre.update(inverse[s][u])
                if not pre:
                    continue
                new_blocks = []
                for bi, block in enumerate(blocks):
                    inside = block & pre
                    outside = block - pre
                    if inside and outside:
                        new_blocks.append(inside)
                        new_blocks.append(outside)
                        # Hopcroft: enqueue the smaller half (or
                        # replace the block in the worklist).
                        if bi in worklist:
                            worklist.remove(bi)
                            worklist.append(len(new_blocks) - 2)
                            worklist.append(len(new_blocks) - 1)
                        else:
                            smaller = inside if len(inside) \
                                <= len(outside) else outside
                            worklist.append(
                                len(new_blocks) - 2
                                if smaller is inside
                                else len(new_blocks) - 1)
                    else:
                        new_blocks.append(block)
                        if bi in worklist:
                            worklist[worklist.index(bi)] = \
                                len(new_blocks) - 1
                blocks = new_blocks
        block_of = {}
        for bi, block in enumerate(blocks):
            for u in block:
                block_of[u] = bi
        # Renumber breadth-first from the start block.
        order = []
        seen = {block_of[start]}
        queue = [block_of[start]]
        while queue:
            bi = queue.pop(0)
            order.append(bi)
            rep = next(iter(blocks[bi]))
            for s in range(k):
                nb = block_of[nxt(rep, s)]
                if nb not in seen:
                    seen.add(nb)
                    queue.append(nb)
        # Any block not reached (cannot happen for reachable
        # states, but keep the output total).
        for bi in range(len(blocks)):
            if bi not in seen:
                order.append(bi)
        new_index = {bi: i + 1 for i, bi in enumerate(order)}
        m = len(blocks)
        trans2 = np.zeros((m, k))
        accept2 = np.zeros((1, m))
        for bi in order:
            rep = next(iter(blocks[bi]))
            row = new_index[bi] - 1
            accept2[0, row] = 1.0 if is_accept(rep) else 0.0
            for s in range(k):
                trans2[row, s] = new_index[block_of[nxt(rep, s)]]
        mapping = [new_index[block_of[i]] if reachable[i] else 0
                   for i in range(n)]
        fields = ["trans", "accept", "mapping", "nStates",
                  "nReachable", "nMinimized", "sinkAdded", "start"]
        row = {
            "trans": trans2,
            "accept": accept2,
            "mapping": np.array([mapping], dtype=float),
            "nStates": num(n),
            "nReachable": num(len(states)),
            "nMinimized": num(m),
            "sinkAdded": num(1 if sink_added else 0),
            "start": num(new_index[block_of[start]]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [trans2, info])

    return {
        "dfaminimize": (
            dfaminimize,
            "[trans2, info] = dfaminimize(trans, accept, start)\n"
            "کمینه‌سازی DFA به روش هاپکرافت: trans(i,s) حالت بعدی "
            "یک‌مبنا یا صفر برای گذار گمشده است. حالت‌های "
            "دست‌نیافتنی حذف و گذارهای گمشده با یک چاهک کامل "
            "می‌شوند و پالایش افراز حالت‌های هم‌ارز را ادغام "
            "می‌کند. DFA کمینه از حالت آغاز پهناپیمایی شماره‌گذاری "
            "می‌شود و mapping شمارهٔ تازهٔ هر حالت اصلی را می‌دهد "
            "(صفر یعنی دست‌نیافتنی).\n"
            "مثال: [trans2, info] = dfaminimize([2 3;2 2;3 3], "
            "[0 1 1])",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
