"""Phase 496: single-allocation p-hub median network design.

Nodes at xy, flow(i,j) from i to j.  Exactly p hubs are opened and
every node is allocated to one hub; flow i->j travels i -> hub(i) ->
hub(j) -> j costing flow*(d(i,hub(i)) + alpha*d(hub(i),hub(j)) +
d(hub(j),j)) with inter-hub discount alpha in [0,1].  Hub sets are
enumerated exactly when C(n,p) is at most 20000 (otherwise greedy
addition plus hub-swap local search); for each hub set the allocation
is improved by best-response moves from the nearest-hub start, which
is exact for p = 1 and for p = n.  Costs are always the true
single-allocation cost of the returned design.
"""
import itertools
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def hubspoke(it, a):
        if len(a) != 4:
            raise EvalError(
                "hubspoke چهار ورودی می‌خواهد: [hubs, cost, info] = "
                "hubspoke(xy, flow, p, alpha)")
        try:
            xy = H["as_array"](a[0])
            flow = H["as_array"](a[1])
        except EvalError:
            raise EvalError("hubspoke: xy و flow باید عددی باشند") from None
        for nm, v in (("xy", xy), ("flow", flow)):
            if isinstance(v, str) or v.dtype == object:
                raise EvalError(f"hubspoke: {nm} باید عددی باشد")
        xy = np.asarray(xy, dtype=float)
        flow = np.asarray(flow, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or xy.shape[0] == 0:
            raise EvalError("hubspoke: xy ماتریس مختصات گره‌هاست")
        n = xy.shape[0]
        if flow.shape != (n, n):
            raise EvalError("hubspoke: flow ماتریس مربعی هم‌اندازهٔ گره‌هاست")
        if not np.all(np.isfinite(xy)) or not np.all(np.isfinite(flow)):
            raise EvalError("hubspoke: مختصات و جریان متناهی‌اند")
        if np.any(flow < 0):
            raise EvalError("hubspoke: جریان‌ها نامنفی‌اند")
        try:
            p = float(H["scalar"](a[2]))
            alpha = float(H["scalar"](a[3]))
        except EvalError:
            raise EvalError("hubspoke: p و alpha اسکالرند") from None
        if p != int(p) or not 1 <= p <= n:
            raise EvalError("hubspoke: p شمار صحیح هاب میان 1 و n است")
        p = int(p)
        if not math.isfinite(alpha) or not 0 <= alpha <= 1:
            raise EvalError(
                "hubspoke: alpha ضریب تخفیف میان‌هاب میان 0 و 1 است")
        if n > 60:
            raise EvalError("hubspoke: حداکثر 60 گره پشتیبانی می‌شود")

        d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2))

        def design_cost(hubs, alloc):
            hub_of = np.array([hubs[alloc[i]] for i in range(n)])
            leg = (d[np.arange(n)[:, None], hub_of[:, None]]
                   + alpha * d[np.ix_(hub_of, hub_of)]
                   + d[hub_of[None, :], np.arange(n)[None, :]])
            return float(np.sum(flow * leg))

        def best_alloc(hubs):
            # Nearest-hub start, hubs allocated to themselves.
            alloc = [int(np.argmin([d[i, hb] for hb in hubs]))
                     for i in range(n)]
            for pos, hb in enumerate(hubs):
                alloc[hb] = pos
            best = design_cost(hubs, alloc)
            improved = True
            guard = 0
            while improved and guard < 100:
                improved = False
                guard += 1
                for i in range(n):
                    if i in hubs:
                        continue
                    cur = alloc[i]
                    for pos in range(len(hubs)):
                        if pos == cur:
                            continue
                        alloc[i] = pos
                        c = design_cost(hubs, alloc)
                        if c < best - 1e-12:
                            best, cur, improved = c, pos, True
                        alloc[i] = cur
            return alloc, best

        combos = math.comb(n, p)
        if combos <= 20000:
            candidates = [list(c) for c in itertools.combinations(range(n), p)]
        else:
            # Greedy addition then hub-swap local search.
            hubs = []
            while len(hubs) < p:
                cand_best = None
                for cand in range(n):
                    if cand in hubs:
                        continue
                    trial = sorted(hubs + [cand])
                    # Pad with nearest duplicates is not allowed; score
                    # partial sets by their own allocation cost.
                    _, c = best_alloc(trial)
                    if cand_best is None or c < cand_best[1]:
                        cand_best = (cand, c)
                hubs.append(cand_best[0])
            hubs = sorted(hubs)
            _, cur = best_alloc(hubs)
            improved = True
            guard = 0
            while improved and guard < 50:
                improved = False
                guard += 1
                for out_pos in range(p):
                    for cand in range(n):
                        if cand in hubs:
                            continue
                        trial = sorted(hubs[:out_pos] + [cand]
                                       + hubs[out_pos + 1:])
                        _, c = best_alloc(trial)
                        if c < cur - 1e-12:
                            hubs, cur, improved = trial, c, True
            candidates = [hubs]
        best = None
        for hubs in candidates:
            alloc, c = best_alloc(hubs)
            if best is None or c < best[2] - 1e-12:
                best = (hubs, alloc, c)
        hubs, alloc, cost = best
        alloc_nodes = np.array([hubs[alloc[i]] + 1 for i in range(n)],
                               dtype=float)
        info = H["StructArray"](
            ["allocation", "totalFlow", "avgCostPerUnit", "exactHubSearch"],
            [[{"allocation": alloc_nodes.reshape(1, -1),
               "totalFlow": np.array([[float(flow.sum())]]),
               "avgCostPerUnit": np.array([[
                   cost / flow.sum() if flow.sum() > 0 else 0.0]]),
               "exactHubSearch": H["logical_scalar"](combos <= 20000)}]])
        return H["multi_out"](
            it, [(np.array(hubs, dtype=float) + 1).reshape(1, -1),
                 np.array([[cost]]), info])

    help_text = (
        "[hubs, cost, info] = hubspoke(xy, flow, p, alpha)\n"
        "طراحی شبکهٔ هاب و پره با تخصیص یگانه: گره‌ها در xy و flow(i,j) "
        "جریان از i به j است؛ دقیقاً p هاب گشوده می‌شود و هر گره به یک "
        "هاب تخصیص می‌یابد. جریان i به j مسیر i تا هابش، میان دو هاب با "
        "ضریب تخفیف alpha میان 0 و 1، و از هاب مقصد تا j را می‌رود و "
        "هزینه‌اش جریان ضرب در همین فاصله‌هاست. مجموعه‌های هاب تا "
        "20000 ترکیب دقیق شمرده می‌شوند و فراتر از آن افزودن حریصانه و "
        "جست‌وجوی محلی تعویض هاب به کار می‌رود؛ تخصیص هر مجموعه با "
        "حرکت بهترین پاسخ از نزدیک‌ترین هاب بهبود می‌یابد و برای p=1 و "
        "p=n دقیق است. info.allocation هاب هر گره است (از 1) و "
        "exactHubSearch می‌گوید جست‌وجوی هاب دقیق بوده یا نه. خروجی "
        "تکی همان hubs است.\n"
        "مثال: [hubs, cost, info] = hubspoke([0 0; 10 0; 20 0], "
        "[0 5 1; 5 0 5; 1 5 0], 1, 0.5)")
    return {"hubspoke": (hubspoke, help_text, (4, 3),
                         "جعبه‌ابزار مهندسی صنایع")}
