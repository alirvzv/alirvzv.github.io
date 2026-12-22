"""Phase 224: capacitated vehicle routing by the Clarke-Wright
savings heuristic (parallel version). Node 1 is the depot; savings
s(i,j) = d(i,1) + d(1,j) - d(i,j) are taken in decreasing order and
two routes are merged at their ends whenever capacity allows."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def mat(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"vrpsavings: {name} باید عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"vrpsavings: {name} باید عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(
                f"vrpsavings: {name} ماتریس دوبعدی ناتهی می‌خواهد")
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"vrpsavings: {name} مقدار نامتناهی یا NaN دارد")
        return a

    def vrpsavings(it, a):
        if len(a) != 3:
            raise EvalError(
                "vrpsavings سه ورودی می‌خواهد: "
                "[routes, total, info] = vrpsavings(D, demand, "
                "capacity)")
        D = mat("D", a[0])
        if D.shape[0] != D.shape[1] or D.shape[0] < 2:
            raise EvalError(
                "vrpsavings: D ماتریس مربعی فاصله‌هاست و گره 1 "
                "انبار است؛ دست‌کم یک مشتری لازم است")
        if np.any(D < 0):
            raise EvalError("vrpsavings: فاصله منفی نمی‌شود")
        if np.any(np.abs(np.diag(D)) > 1e-12):
            raise EvalError("vrpsavings: قطر D باید صفر باشد")
        n = D.shape[0] - 1          # customers are nodes 2..n+1
        demand = mat("demand", a[1]).ravel()
        if demand.size != n:
            raise EvalError(
                f"vrpsavings: demand باید {n} مؤلفه داشته باشد، "
                "یکی برای هر مشتری (گره‌های 2 تا آخر)")
        if np.any(demand < 0):
            raise EvalError("vrpsavings: تقاضا منفی نمی‌شود")
        cap = H["scalar"](a[2])
        if not np.isfinite(cap) or cap <= 0:
            raise EvalError("vrpsavings: capacity عدد مثبت است")
        if np.any(demand > cap):
            bad = int(np.argmax(demand > cap)) + 2
            raise EvalError(
                f"vrpsavings: تقاضای مشتری {bad} از ظرفیت خودرو "
                "بیشتر است؛ مسئله شدنی نیست")
        # Routes as customer lists (0-based customer indices);
        # route_of / position bookkeeping via endpoint checks.
        routes = [[i] for i in range(n)]
        loads = [float(demand[i]) for i in range(n)]
        savings = []
        for i in range(n):
            for j in range(n):
                if i != j:
                    s = D[i + 1, 0] + D[0, j + 1] - D[i + 1, j + 1]
                    savings.append((-s, i, j))
        savings.sort()
        def locate(cust):
            for r, route in enumerate(routes):
                if route and (route[0] == cust or route[-1] == cust):
                    return r
            return None
        for neg_s, i, j in savings:
            if neg_s >= -1e-12:
                continue            # merging must actually save
            ri, rj = locate(i), locate(j)
            if ri is None or rj is None or ri == rj:
                continue
            if loads[ri] + loads[rj] > cap + 1e-12:
                continue
            # i must end its route, j must start its route; flip
            # either route as needed so the join is i -> j.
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
            loads.insert(keep, loads_sum(demand, merged))
        # Deterministic presentation: sort routes by first customer.
        order = sorted(range(len(routes)),
                       key=lambda r: routes[r][0])
        routes = [routes[r] for r in order]
        loads = [loads[r] for r in order]
        total = 0.0
        cells = []
        for route in routes:
            nodes = [0] + [c + 1 for c in route] + [0]
            total += float(sum(D[u, v]
                               for u, v in zip(nodes, nodes[1:])))
            cells.append(np.array(
                [[float(u + 1) for u in nodes]]))
        info = H["StructArray"](
            ["nRoutes", "loads", "capacity"],
            [[{"nRoutes": np.array([[float(len(routes))]]),
               "loads": np.array([loads], dtype=float),
               "capacity": np.array([[float(cap)]])}]])
        return H["multi_out"](it, [
            H["CellArray"]([cells]), np.array([[total]]), info])

    def loads_sum(demand, route):
        return float(sum(demand[c] for c in route))

    help_text = (
        "[routes, total, info] = vrpsavings(D, demand, capacity)\n"
        "مسیریابی خودروی ظرفیت‌دار با ابتکار صرفه‌جویی کلارک-رایت "
        "(نسخهٔ موازی): D ماتریس فاصلهٔ همهٔ گره‌هاست و گره 1 انبار "
        "است؛ demand(i) تقاضای مشتری گره i+1 و capacity ظرفیت هر "
        "خودروست. صرفه‌جویی s(i,j)=D(i,1)+D(1,j)-D(i,j) نزولی "
        "پیموده می‌شود و هرگاه دو مشتری در انتهای دو مسیر جدا باشند "
        "و بار مجموع از ظرفیت نگذرد، مسیرها از همان دو سر به هم "
        "می‌چسبند؛ ادغام با صرفه‌جویی نامثبت انجام نمی‌شود. routes "
        "سلول‌آرایه‌ای است که هر خانه‌اش مسیر یک خودرو از انبار تا "
        "انبار با شمارهٔ گره‌هاست، total مجموع فاصلهٔ همهٔ مسیرها و "
        "info شمار مسیرها و بار هر یک را دارد. خروجی تکی همان "
        "routes است.\n"
        "مثال: [routes, total] = vrpsavings("
        "[0 1 2 3; 1 0 1 3.16; 2 1 0 3.61; 3 3.16 3.61 0], "
        "[1 1 1], 2)")
    return {"vrpsavings": (vrpsavings, help_text, (3, 3),
                           "جعبه‌ابزار مهندسی صنایع")}
