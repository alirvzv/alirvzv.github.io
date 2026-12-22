"""Phase 495: milk-run pickup routing (capacitated VRP).

Depot is row 1 of xy, stops are the remaining rows with pickup
demands; vehicles of given capacity run depot tours costing
fixedCost each plus perKm per unit distance (Euclidean).  Routes are
built by Clarke-Wright parallel savings and polished by 2-opt inside
each route; every stop is served exactly once and no route exceeds
capacity.  Routes are returned as a zero-padded matrix of stop
indices (2..n+1 in xy rows), one route per row.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def milk_run(it, a):
        if len(a) != 5:
            raise EvalError(
                "milk_run پنج ورودی می‌خواهد: [cost, info] = "
                "milk_run(xy, demand, capacity, fixedCost, perKm)")
        try:
            xy = H["as_array"](a[0])
            dem = H["as_array"](a[1])
        except EvalError:
            raise EvalError(
                "milk_run: xy و demand باید عددی باشند") from None
        for nm, v in (("xy", xy), ("demand", dem)):
            if isinstance(v, str) or v.dtype == object:
                raise EvalError(f"milk_run: {nm} باید عددی باشد")
        xy = np.asarray(xy, dtype=float)
        dem = np.asarray(dem, dtype=float)
        if xy.ndim != 2 or xy.shape[1] != 2 or xy.shape[0] < 2:
            raise EvalError(
                "milk_run: xy ماتریس مختصات است و سطر نخست انبار است")
        if dem.ndim != 2 or dem.size == 0 or min(dem.shape) != 1:
            raise EvalError("milk_run: demand بردار ناتهی می‌خواهد")
        dem = dem.ravel()
        n = xy.shape[0] - 1
        if dem.size != n:
            raise EvalError(
                "milk_run: demand یک مؤلفه برای هر توقف می‌خواهد")
        if not np.all(np.isfinite(xy)) or not np.all(np.isfinite(dem)):
            raise EvalError("milk_run: مختصات و تقاضا متناهی‌اند")
        if np.any(dem < 0):
            raise EvalError("milk_run: تقاضای برداشت نامنفی است")
        try:
            cap = float(H["scalar"](a[2]))
            fixed = float(H["scalar"](a[3]))
            per_km = float(H["scalar"](a[4]))
        except EvalError:
            raise EvalError(
                "milk_run: capacity و fixedCost و perKm اسکالرند") from None
        if not all(math.isfinite(v) for v in (cap, fixed, per_km)):
            raise EvalError("milk_run: هزینه‌ها و ظرفیت متناهی‌اند")
        if cap <= 0 or fixed < 0 or per_km < 0:
            raise EvalError(
                "milk_run: capacity مثبت و هزینه‌ها نامنفی‌اند")
        if np.any(dem > cap):
            raise EvalError(
                "milk_run: تقاضای یک توقف از ظرفیت خودرو بیشتر است")
        if n > 200:
            raise EvalError("milk_run: حداکثر 200 توقف پشتیبانی می‌شود")

        d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2))
        # Clarke-Wright savings for merging stop i (end) with j (start).
        savings = []
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                if i != j:
                    savings.append((d[i, 0] + d[0, j] - d[i, j], i, j))
        savings.sort(reverse=True)
        routes = [[i] for i in range(1, n + 1)]
        load = {i: dem[i - 1] for i in range(1, n + 1)}

        def find(stop):
            for r in routes:
                if stop in r:
                    return r
            return None

        for s, i, j in savings:
            if s <= 0 and fixed == 0:
                continue
            ri, rj = find(i), find(j)
            if ri is None or rj is None or ri is rj:
                continue
            if ri[-1] != i or rj[0] != j:
                continue
            merged_load = sum(dem[x - 1] for x in ri + rj)
            if merged_load > cap:
                continue
            # Merge only if it truly saves (distance + one vehicle).
            before = route_len(ri, d) + route_len(rj, d)
            after = route_len(ri + rj, d)
            if per_km * (before - after) + fixed <= 0:
                continue
            routes.remove(ri); routes.remove(rj)
            routes.append(ri + rj)

        routes = [two_opt(r, d) for r in routes]
        lengths = np.array([route_len(r, d) for r in routes])
        loads = np.array([sum(dem[x - 1] for x in r) for r in routes])
        total_dist = float(lengths.sum())
        cost = fixed * len(routes) + per_km * total_dist
        width = max(len(r) for r in routes)
        route_mat = np.zeros((len(routes), width))
        for i, r in enumerate(routes):
            route_mat[i, :len(r)] = np.array(r, dtype=float) + 1.0
        info = H["StructArray"](
            ["routes", "routeLoads", "routeDistances", "nVehicles",
             "totalDistance", "vehicleCost", "distanceCost"],
            [[{"routes": route_mat,
               "routeLoads": loads.reshape(1, -1),
               "routeDistances": lengths.reshape(1, -1),
               "nVehicles": np.array([[float(len(routes))]]),
               "totalDistance": np.array([[total_dist]]),
               "vehicleCost": np.array([[fixed * len(routes)]]),
               "distanceCost": np.array([[per_km * total_dist]])}]])
        return H["multi_out"](it, [np.array([[cost]]), info])

    def route_len(route, d):
        pts = [0] + list(route) + [0]
        return float(sum(d[pts[k], pts[k + 1]]
                         for k in range(len(pts) - 1)))

    def two_opt(route, d):
        r = list(route)
        improved = True
        guard = 0
        while improved and guard < 100:
            improved = False
            guard += 1
            best = route_len(r, d)
            for i in range(len(r) - 1):
                for j in range(i + 1, len(r)):
                    cand = r[:i] + r[i:j + 1][::-1] + r[j + 1:]
                    c = route_len(cand, d)
                    if c < best - 1e-12:
                        r, best, improved = cand, c, True
        return r

    help_text = (
        "[cost, info] = milk_run(xy, demand, capacity, fixedCost, "
        "perKm)\n"
        "مسیر شیر برداشت دوره‌ای: سطر نخست xy انبار و سطرهای دیگر "
        "توقف‌ها با تقاضای برداشت demand‌اند؛ خودروها با ظرفیت capacity "
        "تورهای انبارگرد می‌روند و هر خودرو fixedCost ثابت به‌علاوهٔ "
        "perKm به ازای هر واحد فاصلهٔ اقلیدسی هزینه دارد. مسیرها با "
        "پس‌انداز کلارک-رایت ساخته و درون هر مسیر با 2-opt صیقل "
        "می‌خورند؛ هر توقف دقیقاً یک بار خدمت می‌گیرد و هیچ مسیری از "
        "ظرفیت نمی‌گذرد. info.routes ماتریس مسیرها با صفر پرشده است "
        "(شمارهٔ سطر توقف در xy)، و بار و فاصلهٔ هر مسیر و شمار خودرو "
        "را دارد. خروجی تکی همان cost است.\n"
        "مثال: [cost, info] = milk_run([0 0; 3 0; 4 0; 0 4], "
        "[2 2 2], 4, 100, 1)")
    return {"milk_run": (milk_run, help_text, (5, 2),
                         "جعبه‌ابزار مهندسی صنایع")}
