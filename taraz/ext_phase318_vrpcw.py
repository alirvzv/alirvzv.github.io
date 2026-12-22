"""Phase 318: CVRP by Clarke-Wright savings + local search.

vrpsavings (phase 224) stops at the parallel savings heuristic.
vrpcw keeps that construction, then improves it: intra-route
2-opt on every route, and inter-route relocate (move one customer
to another route, capacity permitting) and swap (exchange two
customers between routes) passes until no improving move exists.
The result is a local optimum for all three neighbourhoods, and
info.cwTotal reports the pre-improvement savings total so the
gain is measurable.  Deterministic: ties break by node index.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def mat(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"vrpcw: {name} باید عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"vrpcw: {name} باید عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"vrpcw: {name} ماتریس دوبعدی ناتهی می‌خواهد")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"vrpcw: {name} مقدار نامتناهی یا NaN دارد")
        return a

    def vrpcw(it, a):
        if len(a) != 3:
            raise EvalError(
                "vrpcw سه ورودی می‌خواهد: "
                "[routes, total, info] = vrpcw(D, demand, capacity)")
        D = mat("D", a[0])
        if D.shape[0] != D.shape[1] or D.shape[0] < 2:
            raise EvalError(
                "vrpcw: D ماتریس مربعی فاصله‌هاست و گره 1 انبار "
                "است؛ دست‌کم یک مشتری لازم است")
        if np.any(D < 0):
            raise EvalError("vrpcw: فاصله منفی نمی‌شود")
        if np.any(np.abs(np.diag(D)) > 1e-12):
            raise EvalError("vrpcw: قطر D باید صفر باشد")
        n = D.shape[0] - 1
        demand = mat("demand", a[1]).ravel()
        if demand.size != n:
            raise EvalError(
                f"vrpcw: demand باید {n} مؤلفه داشته باشد، یکی "
                "برای هر مشتری (گره‌های 2 تا آخر)")
        if np.any(demand < 0):
            raise EvalError("vrpcw: تقاضا منفی نمی‌شود")
        cap = H["scalar"](a[2])
        if not np.isfinite(cap) or cap <= 0:
            raise EvalError("vrpcw: capacity عدد مثبت است")
        if np.any(demand > cap):
            bad = int(np.argmax(demand > cap)) + 2
            raise EvalError(
                f"vrpcw: تقاضای مشتری {bad} از ظرفیت خودرو بیشتر "
                "است؛ مسئله شدنی نیست")

        def route_cost(route):
            nodes = [0] + [c + 1 for c in route] + [0]
            return float(sum(D[u, v]
                             for u, v in zip(nodes, nodes[1:])))

        def total_cost(routes):
            return sum(route_cost(r) for r in routes if r)

        # --- Clarke-Wright parallel savings (as phase 224) ---
        routes = [[i] for i in range(n)]
        loads = [float(demand[i]) for i in range(n)]
        savings = sorted(
            (-(D[i + 1, 0] + D[0, j + 1] - D[i + 1, j + 1]), i, j)
            for i in range(n) for j in range(n) if i != j)

        def locate(cust):
            for r, route in enumerate(routes):
                if route and (route[0] == cust or route[-1] == cust):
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
            loads.insert(keep, float(demand[merged].sum()))
        cw_total = total_cost(routes)

        # --- Improvement: 2-opt, relocate, swap to local optimum ---
        def two_opt(route):
            improved = True
            while improved and len(route) > 2:
                improved = False
                base = route_cost(route)
                for i in range(len(route) - 1):
                    for j in range(i + 1, len(route)):
                        cand = (route[:i] + route[i:j + 1][::-1]
                                + route[j + 1:])
                        if route_cost(cand) < base - 1e-12:
                            route, improved = cand, True
                            break
                    if improved:
                        break
            return route

        routes = [two_opt(r) for r in routes]
        moves = 0
        improved = True
        while improved:
            improved = False
            base = total_cost(routes)
            # Relocate one customer to another route.
            for ri in range(len(routes)):
                for ci in range(len(routes[ri])):
                    cust = routes[ri][ci]
                    rest = routes[ri][:ci] + routes[ri][ci + 1:]
                    for rj in range(len(routes)):
                        if rj == ri:
                            continue
                        if (demand[routes[rj]].sum() + demand[cust]
                                > cap + 1e-12):
                            continue
                        for pos in range(len(routes[rj]) + 1):
                            cand = [list(r) for r in routes]
                            cand[ri] = rest
                            cand[rj] = (routes[rj][:pos] + [cust]
                                        + routes[rj][pos:])
                            cand = [two_opt(r) for r in cand if r]
                            if total_cost(cand) < base - 1e-12:
                                routes, improved = cand, True
                                moves += 1
                                break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                continue
            # Swap two customers between routes.
            for ri in range(len(routes)):
                for rj in range(ri + 1, len(routes)):
                    for ci in range(len(routes[ri])):
                        for cj in range(len(routes[rj])):
                            cand = [list(r) for r in routes]
                            cand[ri][ci], cand[rj][cj] = \
                                cand[rj][cj], cand[ri][ci]
                            if (demand[cand[ri]].sum() > cap + 1e-12
                                    or demand[cand[rj]].sum()
                                    > cap + 1e-12):
                                continue
                            cand = [two_opt(r) for r in cand]
                            if total_cost(cand) < base - 1e-12:
                                routes, improved = cand, True
                                moves += 1
                                break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    break
        routes = sorted([r for r in routes if r],
                        key=lambda r: r[0])
        loads = [float(demand[r].sum()) for r in routes]
        total = total_cost(routes)
        cells = [np.array([[1.0] + [float(c + 2) for c in r]
                            + [1.0]]) for r in routes]
        info = H["StructArray"](
            ["nRoutes", "loads", "capacity", "cwTotal", "moves"],
            [[{"nRoutes": np.array([[float(len(routes))]]),
               "loads": np.array([loads], dtype=float),
               "capacity": np.array([[float(cap)]]),
               "cwTotal": np.array([[cw_total]]),
               "moves": np.array([[float(moves)]])}]])
        return H["multi_out"](
            it, [H["CellArray"]([cells]), np.array([[total]]), info])

    help_text = (
        "[routes, total, info] = vrpcw(D, demand, capacity)\n"
        "مسیریابی خودروی ظرفیت‌دار با صرفه‌جویی کلارک-رایت و "
        "بهبود محلی: D ماتریس فاصلهٔ همهٔ گره‌هاست و گره 1 انبار "
        "است؛ demand(i) تقاضای مشتری گره i+1 و capacity ظرفیت هر "
        "خودروست. نخست ساخت موازی صرفه‌جویی s(i,j)=D(i,1)+D(1,j)"
        "-D(i,j) انجام می‌شود، سپس تا رسیدن به بهینهٔ محلی سه "
        "همسایگی پیموده می‌شود: 2-opt درون هر مسیر، جابه‌جایی یک "
        "مشتری میان مسیرها با رعایت ظرفیت، و تعویض دو مشتری میان "
        "دو مسیر. routes سلول‌آرایهٔ مسیرها از انبار تا انبار با "
        "شمارهٔ گره، total مجموع فاصله و info.cwTotal مجموع پیش "
        "از بهبود است تا سود بهبود سنجیده شود؛ info.moves شمار "
        "حرکت‌های بهبوددهندهٔ میان‌مسیری است. خروجی تکی همان "
        "routes است.\n"
        "مثال: [routes, total] = vrpcw("
        "[0 1 2 3; 1 0 1 3.16; 2 1 0 3.61; 3 3.16 3.61 0], "
        "[1 1 1], 2)")
    return {"vrpcw": (vrpcw, help_text, (3, 3),
                       "جعبه‌ابزار مهندسی صنایع")}
