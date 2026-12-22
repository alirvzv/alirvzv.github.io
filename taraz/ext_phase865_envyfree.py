"""Phase 865: envy-free fair division (envyfree, adjustedwinner).

envyfree: indivisible items, values is agents x items
(nonnegative).  Envy-graph cycle elimination (Lipton et al.)
produces an EF1 allocation: nobody envies another after removing
at most one item from the other's bundle.  Before each item is
handed out, envy cycles are rotated away and the item goes to a
source of the envy graph (somebody nobody envies... precisely a
node with no incoming envy edge), smallest index on ties.

adjustedwinner: two agents, divisible items, points matrix 2 x
items.  The Brams-Taylor adjusted winner procedure: each item to
its higher valuer, then the smallest-ratio items of the richer
agent are transferred (the last one fractionally) until both
totals are equal -- envy-free, equitable and efficient.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def values_matrix(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"{name}: ماتریس ارزش عددی است، نه رشته")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"{name}: ارزش‌ها مختلط نیستند")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.size == 0:
            raise EvalError(f"{name}: ماتریس ارزش ناتهی است")
        if not np.all(np.isfinite(arr)) or np.any(arr < 0):
            raise EvalError(f"{name}: ارزش‌ها متناهی و نامنفی‌اند")
        return arr

    def envyfree(it, a):
        if len(a) != 1:
            raise EvalError(
                "envyfree یک ورودی می‌خواهد: "
                "[alloc, info] = envyfree(values)")
        V = values_matrix(a[0], "envyfree")
        agents, items = V.shape
        if agents > 200 or items > 5000:
            raise EvalError("envyfree: مسئله بیش از اندازه بزرگ است")
        bundles = [[] for _ in range(agents)]

        def utility(i, bundle):
            return float(sum(V[i, j] for j in bundle))

        def envy_edges():
            # edge i -> j when i strictly envies j's bundle
            edges = [[] for _ in range(agents)]
            for i in range(agents):
                own = utility(i, bundles[i])
                for j in range(agents):
                    if i != j and utility(i, bundles[j]) > own + 1e-12:
                        edges[i].append(j)
            return edges

        def find_cycle(edges):
            color = [0] * agents      # 0 white 1 grey 2 black
            stack = []

            def visit(u):
                color[u] = 1
                stack.append(u)
                for w in edges[u]:
                    if color[w] == 1:
                        return stack[stack.index(w):]
                    if color[w] == 0:
                        found = visit(w)
                        if found:
                            return found
                stack.pop()
                color[u] = 2
                return None

            for u in range(agents):
                if color[u] == 0:
                    found = visit(u)
                    if found:
                        return found
            return None

        # Order items by descending total value: valuable first.
        order = sorted(range(items),
                       key=lambda j: (-V[:, j].sum(), j))
        cap = items * (agents + 2) + 10
        steps = 0
        for item in order:
            while True:
                steps += 1
                if steps > cap:
                    raise EvalError(
                        "envyfree: سقف گام‌های حذف چرخه گذشت")
                cycle = find_cycle(envy_edges())
                if not cycle:
                    break
                # Rotate bundles along the cycle: each member
                # takes the bundle of the agent they envy.
                held = [bundles[u] for u in cycle]
                for idx, u in enumerate(cycle):
                    bundles[u] = held[(idx + 1) % len(cycle)]
            edges = envy_edges()
            indegree = [0] * agents
            for i in range(agents):
                for j in edges[i]:
                    indegree[j] += 1
            sources = [i for i in range(agents) if indegree[i] == 0]
            if not sources:
                raise EvalError("envyfree: گراف حسادت سرچشمه ندارد")
            bundles[min(sources)].append(item)
        alloc = np.zeros((agents, items))
        for i, bundle in enumerate(bundles):
            for j in bundle:
                alloc[i, j] = 1.0
        own = np.array([utility(i, bundles[i]) for i in range(agents)])
        envy = np.zeros((agents, agents))
        for i in range(agents):
            for j in range(agents):
                envy[i, j] = utility(i, bundles[j]) - own[i]
        # EF1 audit: for every envied bundle, removing its best
        # item (for the envier) must kill the envy.
        ef1 = 1
        for i in range(agents):
            for j in range(agents):
                if envy[i, j] > 1e-9:
                    best_item = max((V[i, k] for k in bundles[j]),
                                    default=0.0)
                    if envy[i, j] - best_item > 1e-9:
                        ef1 = 0
        fields = ["utilities", "envyMatrix", "maxEnvy", "ef1",
                  "itemsPerAgent"]
        row = {
            "utilities": np.array([own]),
            "envyMatrix": envy,
            "maxEnvy": num(max(0.0, float(envy.max()))),
            "ef1": num(ef1),
            "itemsPerAgent": np.array(
                [[len(b) for b in bundles]], dtype=float),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [alloc, info])

    def adjustedwinner(it, a):
        if len(a) != 1:
            raise EvalError(
                "adjustedwinner یک ورودی می‌خواهد: "
                "[alloc, info] = adjustedwinner(points)")
        P = values_matrix(a[0], "adjustedwinner")
        if P.shape[0] != 2:
            raise EvalError(
                "adjustedwinner: points دقیقاً دو سطر دارد (دو طرف)")
        items = P.shape[1]
        if items > 10000:
            raise EvalError("adjustedwinner: اقلام بیش از اندازه‌اند")
        totals = P.sum(axis=1)
        if np.any(totals <= 0):
            raise EvalError(
                "adjustedwinner: مجموع امتیاز هر طرف مثبت است")
        # Normalize each side to 100 points.
        Q = P * (100.0 / totals)[:, None]
        alloc = np.zeros((2, items))
        for j in range(items):
            if Q[0, j] >= Q[1, j]:
                alloc[0, j] = 1.0
            else:
                alloc[1, j] = 1.0
        own = np.array([float((alloc[i] * Q[i]).sum())
                        for i in range(2)])
        split_item = 0
        if abs(own[0] - own[1]) > 1e-12:
            rich = 0 if own[0] > own[1] else 1
            poor = 1 - rich
            held = [j for j in range(items) if alloc[rich, j] == 1.0]
            # Transfer smallest ratio (rich value / poor value)
            # first; items the poor side values at zero go last
            # and never need splitting unless nothing else moves.
            def ratio(j):
                return (Q[rich, j] / Q[poor, j]
                        if Q[poor, j] > 0 else math.inf)
            held.sort(key=lambda j: (ratio(j), j))
            for j in held:
                gap = own[rich] - own[poor]
                if gap <= 1e-12:
                    break
                # Fraction x of item j equalizes the totals:
                # own_rich - x*Q[rich,j] = own_poor + x*Q[poor,j]
                denom = Q[rich, j] + Q[poor, j]
                x = gap / denom if denom > 0 else 0.0
                if x >= 1.0:
                    alloc[rich, j] = 0.0
                    alloc[poor, j] = 1.0
                    own[rich] -= Q[rich, j]
                    own[poor] += Q[poor, j]
                else:
                    alloc[rich, j] = 1.0 - x
                    alloc[poor, j] = x
                    own[rich] -= x * Q[rich, j]
                    own[poor] += x * Q[poor, j]
                    split_item = j + 1
                    break
        envy = np.array([[0.0, float((alloc[1] * Q[0]).sum()) - own[0]],
                         [float((alloc[0] * Q[1]).sum()) - own[1], 0.0]])
        fields = ["utilities", "envyMatrix", "splitItem",
                  "normalizedPoints"]
        row = {
            "utilities": np.array([own]),
            "envyMatrix": envy,
            "splitItem": num(split_item),
            "normalizedPoints": Q,
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [alloc, info])

    return {
        "envyfree": (
            envyfree,
            "[alloc, info] = envyfree(values)\n"
            "تقسیم عادلانهٔ اقلام تقسیم‌ناپذیر: سطر i ماتریس values "
            "ارزش هر قلم برای عامل i است. حذف چرخه‌های گراف حسادت "
            "تخصیص EF1 می‌سازد: هیچ‌کس پس از برداشتن حداکثر یک قلم "
            "از سهم دیگری به او حسادت نمی‌کند. alloc ماتریس صفر و یک "
            "عامل×قلم است؛ info مطلوبیت هر عامل، ماتریس حسادت "
            "(ارزش سهم دیگری منهای سهم خود)، بیشینهٔ حسادت و پرچم "
            "راستی‌آزمایی EF1 را می‌دهد.\n"
            "مثال: [alloc, info] = envyfree([10 1 4; 1 10 4])",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
        "adjustedwinner": (
            adjustedwinner,
            "[alloc, info] = adjustedwinner(points)\n"
            "برندهٔ تعدیل‌شدهٔ برامز–تیلور برای دو طرف و اقلام "
            "تقسیم‌پذیر: points ماتریس ۲×اقلام امتیازهاست و هر سطر "
            "به مجموع ۱۰۰ نرمال می‌شود. هر قلم نخست به طرفی می‌رسد "
            "که بیشتر می‌ارزدش، سپس اقلام طرف ثروتمندتر به ترتیب "
            "نسبت ارزش کوچک‌تر منتقل می‌شوند تا مجموع دو طرف برابر "
            "شود؛ قلم آخر ممکن است کسری تقسیم شود. نتیجه بی‌حسادت، "
            "برابر و کاراست. alloc سهم کسری هر طرف از هر قلم و info "
            "مطلوبیت برابرشده، ماتریس حسادت و قلم تقسیم‌شده را می‌دهد.\n"
            "مثال: [alloc, info] = adjustedwinner([60 40; 30 70])",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
