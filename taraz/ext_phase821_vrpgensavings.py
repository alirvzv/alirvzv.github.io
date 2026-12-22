"""Phase 821: capacitated VRP by generalized Clarke-Wright
savings with multi-start parameters and local search.  The plain
savings heuristic already exists (vrpsavings, and vrpcw with local
search); this stronger variant uses the Gaskell/Yellow generalized
saving s(i,j) = d(i,1)+d(1,j) - lambda*d(i,j)
+ mu*|d(i,1)-d(1,j)| over a fixed (lambda, mu) grid, polishes
every construction with intra-route 2-opt plus inter-route
relocate (single and pairs), swap, and keeps the best actual
total.  The (1,0) start is included, so the result is never worse
than plain savings with the same local search.
"""

_GRID = [(1.0, 0.0), (0.8, 0.0), (1.2, 0.0), (1.0, 0.5),
         (1.0, -0.5), (0.8, 0.5), (1.2, -0.5), (0.6, 0.0),
         (1.4, 0.0)]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def mat(name, v):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                f"vrpgensavings: {name} باید عددی باشد") from None
        if a.ndim != 2 or a.size == 0:
            raise EvalError(
                f"vrpgensavings: {name} ماتریس دوبعدی ناتهی است")
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"vrpgensavings: {name} مقدار نامتناهی دارد")
        return a

    def vrpgensavings(it, a):
        if len(a) != 3:
            raise EvalError(
                "vrpgensavings سه ورودی می‌خواهد: "
                "[routes, total, info] = vrpgensavings(D, demand, "
                "capacity)")
        dist = mat("D", a[0])
        if dist.shape[0] != dist.shape[1] or dist.shape[0] < 2:
            raise EvalError(
                "vrpgensavings: D ماتریس مربعی فاصله‌هاست و گره ۱ "
                "انبار است؛ دست‌کم یک مشتری لازم است")
        if np.any(dist < 0) or np.any(np.abs(np.diag(dist)) > 1e-12):
            raise EvalError(
                "vrpgensavings: فاصله نامنفی و قطر D صفر است")
        n = dist.shape[0] - 1
        if n > 120:
            raise EvalError(
                "vrpgensavings: حداکثر ۱۲۰ مشتری پشتیبانی می‌شود")
        demand = mat("demand", a[1]).ravel()
        if demand.size != n:
            raise EvalError(
                f"vrpgensavings: demand باید {n} مؤلفه داشته "
                "باشد، یکی برای هر مشتری (گره‌های ۲ تا آخر)")
        if np.any(demand < 0):
            raise EvalError("vrpgensavings: تقاضا منفی نمی‌شود")
        try:
            cap = float(H["scalar"](a[2]))
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                "vrpgensavings: capacity عدد است") from None
        if not np.isfinite(cap) or cap <= 0:
            raise EvalError("vrpgensavings: capacity عدد مثبت است")
        if np.any(demand > cap):
            bad = int(np.argmax(demand > cap)) + 2
            raise EvalError(
                f"vrpgensavings: تقاضای مشتری {bad} از ظرفیت "
                "خودرو بیشتر است؛ مسئله شدنی نیست")

        def route_cost(route):
            nodes = [0] + [c + 1 for c in route] + [0]
            return float(sum(dist[u, v]
                             for u, v in zip(nodes, nodes[1:])))

        def total_cost(routes):
            return sum(route_cost(r) for r in routes)

        def construct(lam, mu):
            routes = [[i] for i in range(n)]
            loads = [float(demand[i]) for i in range(n)]
            savings = []
            for i in range(n):
                for j in range(n):
                    if i != j:
                        s = (dist[i + 1, 0] + dist[0, j + 1]
                             - lam * dist[i + 1, j + 1]
                             + mu * abs(dist[i + 1, 0]
                                        - dist[0, j + 1]))
                        savings.append((-s, i, j))
            savings.sort()

            def locate(cust):
                for r, route in enumerate(routes):
                    if route and (route[0] == cust
                                  or route[-1] == cust):
                        return r
                return None

            for neg_s, i, j in savings:
                if neg_s >= -1e-12:
                    continue
                ri, rj = locate(i), locate(j)
                if ri is None or rj is None or ri == rj:
                    continue
                if loads[ri] + loads[rj] > cap + 1e-12:
                    continue
                route_i, route_j = routes[ri], routes[rj]
                if route_i[-1] != i:
                    route_i = route_i[::-1]
                if route_j[0] != j:
                    route_j = route_j[::-1]
                merged = route_i + route_j
                keep = min(ri, rj)
                routes = [r for t, r in enumerate(routes)
                          if t not in (ri, rj)]
                loads = [l for t, l in enumerate(loads)
                         if t not in (ri, rj)]
                routes.insert(keep, merged)
                loads.insert(keep, float(
                    sum(demand[c] for c in merged)))
            return routes

        def two_opt(route):
            route = list(route)
            improved = True
            guard = 0
            while improved and guard < 10000:
                improved = False
                guard += 1
                base = route_cost(route)
                for i in range(len(route) - 1):
                    for j in range(i + 1, len(route)):
                        cand = (route[:i]
                                + route[i:j + 1][::-1]
                                + route[j + 1:])
                        if route_cost(cand) < base - 1e-12:
                            route = cand
                            improved = True
                            break
                    if improved:
                        break
            return route

        def polish(routes):
            routes = [two_opt(r) for r in routes if r]
            moves = 0
            improved = True
            while improved and moves < 10000:
                improved = False
                loads = [float(sum(demand[c] for c in r))
                         for r in routes]
                # Relocate a segment of length 1 or 2.
                for seg_len in (1, 2):
                    if improved:
                        break
                    for ri in range(len(routes)):
                        if improved:
                            break
                        for start in range(
                                len(routes[ri]) - seg_len + 1):
                            if improved:
                                break
                            seg = routes[ri][start:start + seg_len]
                            seg_load = float(
                                sum(demand[c] for c in seg))
                            rest = (routes[ri][:start]
                                    + routes[ri][start + seg_len:])
                            base = route_cost(routes[ri])
                            for rj in range(len(routes)):
                                if rj == ri:
                                    continue
                                if loads[rj] + seg_load > cap + 1e-12:
                                    continue
                                for pos in range(
                                        len(routes[rj]) + 1):
                                    cand_j = (routes[rj][:pos] + seg
                                              + routes[rj][pos:])
                                    gain = (base
                                            + route_cost(routes[rj])
                                            - route_cost(rest)
                                            - route_cost(cand_j))
                                    if gain > 1e-12:
                                        routes[ri] = rest
                                        routes[rj] = cand_j
                                        routes = [two_opt(r)
                                                  for r in routes
                                                  if r]
                                        moves += 1
                                        improved = True
                                        break
                                if improved:
                                    break
                if improved:
                    continue
                # Swap one customer between two routes.
                loads = [float(sum(demand[c] for c in r))
                         for r in routes]
                for ri in range(len(routes)):
                    if improved:
                        break
                    for rj in range(ri + 1, len(routes)):
                        if improved:
                            break
                        base = (route_cost(routes[ri])
                                + route_cost(routes[rj]))
                        for i in range(len(routes[ri])):
                            if improved:
                                break
                            for j in range(len(routes[rj])):
                                ci, cj = routes[ri][i], routes[rj][j]
                                if (loads[ri] - demand[ci]
                                        + demand[cj] > cap + 1e-12
                                        or loads[rj] - demand[cj]
                                        + demand[ci] > cap + 1e-12):
                                    continue
                                cand_i = list(routes[ri])
                                cand_j = list(routes[rj])
                                cand_i[i], cand_j[j] = cj, ci
                                if (route_cost(cand_i)
                                        + route_cost(cand_j)
                                        < base - 1e-12):
                                    routes[ri] = cand_i
                                    routes[rj] = cand_j
                                    routes = [two_opt(r)
                                              for r in routes if r]
                                    moves += 1
                                    improved = True
                                    break
            return routes, moves

        best = None
        starts = []
        for lam, mu in _GRID:
            built = construct(lam, mu)
            cw_total = total_cost(built)
            polished, moves = polish(built)
            final = total_cost(polished)
            starts.append([lam, mu, cw_total, final])
            if best is None or final < best[0] - 1e-12:
                best = (final, polished, lam, mu, moves)
        total, routes, best_lam, best_mu, best_moves = best
        order = sorted(range(len(routes)),
                       key=lambda r: routes[r][0])
        routes = [routes[r] for r in order]
        loads = [float(sum(demand[c] for c in r)) for r in routes]
        cells = [np.array([[1.0] + [float(c + 2) for c in r]
                            + [1.0]]) for r in routes]
        fields = ["nRoutes", "loads", "capacity", "bestLambda",
                  "bestMu", "starts", "moves"]
        row = {
            "nRoutes": np.array([[float(len(routes))]]),
            "loads": np.array([loads], dtype=float),
            "capacity": np.array([[cap]]),
            "bestLambda": np.array([[best_lam]]),
            "bestMu": np.array([[best_mu]]),
            "starts": np.array(starts, dtype=float),
            "moves": np.array([[float(best_moves)]]),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [H["CellArray"]([cells]),
                                   np.array([[total]]), info])

    help_text = (
        "[routes, total, info] = vrpgensavings(D, demand, "
        "capacity)\n"
        "مسیریابی خودروی ظرفیت‌دار با صرفه‌جویی تعمیم‌یافتهٔ "
        "کلارک-رایت: D ماتریس فاصلهٔ همهٔ گره‌هاست و گره ۱ انبار "
        "است؛ demand(i) تقاضای مشتری گره i+1 و capacity ظرفیت هر "
        "خودروست. صرفه‌جویی تعمیم‌یافتهٔ گسکل–یلو "
        "s(i,j)=D(i,1)+D(1,j)-lambda*D(i,j)+mu*|D(i,1)-D(1,j)| "
        "روی شبکهٔ ثابت نه جفت (lambda,mu) — از جمله (۱,۰) یعنی "
        "صرفه‌جویی ساده — چندشروعی اجرا می‌شود؛ هر ساخت با 2-opt "
        "درون‌مسیری و جابه‌جایی تک‌مشتری و جفت‌مشتری و تعویض "
        "میان‌مسیری صیقل می‌خورد و بهترین مجموع واقعی می‌ماند، "
        "پس نتیجه از صرفه‌جویی ساده با همان بهبود محلی بدتر "
        "نمی‌شود. routes سلول‌آرایهٔ مسیرها از انبار تا انبار، "
        "total مجموع فاصله و info بهترین پارامترها و جدول هر "
        "شروع [lambda mu مجموع‌ساخت مجموع‌نهایی] را می‌دهد. "
        "حداکثر ۱۲۰ مشتری.\n"
        "مثال: [routes, total, info] = vrpgensavings("
        "[0 1 2 1 2; 1 0 1 2 3; 2 1 0 3 4; 1 2 3 0 1; "
        "2 3 4 1 0], [1 1 1 1], 2)")
    return {"vrpgensavings": (vrpgensavings, help_text, (3, 3),
                              "جعبه‌ابزار مهندسی صنایع")}
