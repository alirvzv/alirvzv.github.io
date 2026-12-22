"""Phase 198: vrptw -- vehicle routing with time windows: Solomon
insertion construction plus 2-opt / relocate / swap local search,
waiting allowed, service times, optional fleet cap."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def vrptw(it, a):
        if len(a) < 4:
            raise EvalError("vrptw: vrptw(coords, demand, capacity,"
                            " windows, service)")
        coords = np.asarray(H["as_array"](a[0]), dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 2 or \
                coords.shape[0] < 2 or not np.isfinite(coords).all():
            raise EvalError("vrptw: coords ماتریس Nx2 مختصات گره‌هاست "
                            "(سطر نخست انبار)")
        N = coords.shape[0]
        opts = H["name_value"]("vrptw", list(a[5:]),
                               ["Speed", "Vehicles", "Depot"])
        depot = int(H["scalar"](opts["Depot"])) - 1 \
            if "Depot" in opts else 0
        if not 0 <= depot < N:
            raise EvalError("vrptw: Depot شمارهٔ گرهٔ انبار است")
        demand = np.asarray(H["as_array"](a[1]), dtype=float).ravel()
        if demand.size == N - 1:
            full = np.zeros(N)
            idx = [i for i in range(N) if i != depot]
            full[idx] = demand
            demand = full
        if demand.size != N or not np.isfinite(demand).all() or \
                (demand < 0).any():
            raise EvalError("vrptw: demand بردار تقاضای مشتریان "
                            f"({N-1}) یا همهٔ گره‌ها ({N}) نامنفی است")
        capacity = H["scalar"](a[2])
        if capacity <= 0:
            raise EvalError("vrptw: capacity مثبت است")
        windows = np.asarray(H["as_array"](a[3]), dtype=float)
        if windows.shape != (N, 2) or not np.isfinite(windows).all():
            raise EvalError(f"vrptw: windows ماتریس {N}x2 "
                            "[ready due] هر گره است (سطر انبار هم)")
        if (windows[:, 0] > windows[:, 1]).any():
            bad = int(np.argmax(windows[:, 0] > windows[:, 1])) + 1
            raise EvalError(f"vrptw: پنجرهٔ گرهٔ {bad} وارونه است "
                            "(ready > due)")
        service = np.zeros(N)
        if len(a) >= 5:
            sv = np.asarray(H["as_array"](a[4]), dtype=float).ravel()
            if sv.size == 1:
                service[:] = sv[0]
            elif sv.size == N - 1:
                idx = [i for i in range(N) if i != depot]
                service[idx] = sv
            elif sv.size == N:
                service = sv.copy()
            else:
                raise EvalError("vrptw: service اسکالر یا بردار "
                                "مشتریان/گره‌هاست")
            if not np.isfinite(service).all() or (service < 0).any():
                raise EvalError("vrptw: service نامنفی و متناهی است")
        service[depot] = 0.0
        speed = H["scalar"](opts["Speed"]) if "Speed" in opts else 1.0
        if speed <= 0:
            raise EvalError("vrptw: Speed مثبت است")
        vehicles = int(H["scalar"](opts["Vehicles"])) \
            if "Vehicles" in opts else None
        if vehicles is not None and vehicles < 1:
            raise EvalError("vrptw: Vehicles دست‌کم 1 است")
        customers = [i for i in range(N) if i != depot]
        over = [i + 1 for i in customers if demand[i] > capacity]
        if over:
            raise EvalError(
                f"vrptw: تقاضای مشتری {over[0]} از ظرفیت خودرو "
                "بیشتر است؛ هرگز شدنی نیست")
        D = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2)
                    .sum(axis=2))
        travel = D / speed

        def simulate(route):
            """route: customer list.  -> (feasible, distance, return
            time).  Depart depot at its ready time; waiting allowed;
            service must start by due; return by depot due."""
            if sum(demand[i] for i in route) > capacity + 1e-9:
                return False, np.inf, np.inf
            t = windows[depot, 0]
            prev, dist = depot, 0.0
            for node in route:
                dist += D[prev, node]
                t += travel[prev, node]
                if t > windows[node, 1] + 1e-9:
                    return False, np.inf, np.inf
                t = max(t, windows[node, 0]) + service[node]
                prev = node
            dist += D[prev, depot]
            t += travel[prev, depot]
            if t > windows[depot, 1] + 1e-9:
                return False, np.inf, np.inf
            return True, dist, t

        for i in customers:
            ok, _, _ = simulate([i])
            if not ok:
                raise EvalError(
                    f"vrptw: مشتری {i+1} حتی با مسیر تک‌مشتری در "
                    "پنجرهٔ زمانی‌اش نمی‌نشیند")

        # ---- Solomon-style insertion construction
        unrouted = set(customers)
        routes = []
        while unrouted:
            # seed: earliest due (then farthest) unrouted customer
            seed = min(unrouted,
                       key=lambda i: (windows[i, 1], -D[depot, i]))
            route = [seed]
            unrouted.remove(seed)
            while True:
                _, base, _ = simulate(route)
                best = None
                for i in unrouted:
                    for pos in range(len(route) + 1):
                        cand = route[:pos] + [i] + route[pos:]
                        ok, dist, _ = simulate(cand)
                        if ok and (best is None or
                                   dist - base < best[0] - 1e-12):
                            best = (dist - base, i, pos)
                if best is None:
                    break
                route.insert(best[2], best[1])
                unrouted.remove(best[1])
            routes.append(route)
        if vehicles is not None and len(routes) > vehicles:
            raise EvalError(
                f"vrptw: با {vehicles} خودرو شدنی نیست؛ دست‌کم "
                f"{len(routes)} مسیر لازم شد (ظرفیت یا پنجره‌ها)")

        # ---- local search: 2-opt, relocate, swap
        def total_of(rs):
            return sum(simulate(r)[1] for r in rs if r)

        improved = True
        rounds = 0
        while improved and rounds < 200:
            improved = False
            rounds += 1
            # intra-route 2-opt
            for ri in range(len(routes)):
                r = routes[ri]
                _, base, _ = simulate(r)
                for i in range(len(r) - 1):
                    for j in range(i + 1, len(r)):
                        cand = r[:i] + r[i:j + 1][::-1] + r[j + 1:]
                        ok, dist, _ = simulate(cand)
                        if ok and dist < base - 1e-9:
                            routes[ri] = cand
                            r, base = cand, dist
                            improved = True
            # relocate one customer to another route (or new route
            # only if the fleet cap allows and it pays)
            for ri in range(len(routes)):
                for ci in range(len(routes[ri])):
                    cust = routes[ri][ci]
                    rest = routes[ri][:ci] + routes[ri][ci + 1:]
                    base = total_of(routes)
                    for rj in range(len(routes)):
                        if rj == ri:
                            continue
                        for pos in range(len(routes[rj]) + 1):
                            cand = [list(r) for r in routes]
                            cand[ri] = rest
                            cand[rj] = routes[rj][:pos] + [cust] + \
                                routes[rj][pos:]
                            cand = [r for r in cand if r]
                            if all(simulate(r)[0] for r in cand) and \
                                    total_of(cand) < base - 1e-9:
                                routes = cand
                                improved = True
                                break
                        if improved:
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                continue
            # swap pairs across routes
            for ri in range(len(routes)):
                for rj in range(ri + 1, len(routes)):
                    base = total_of(routes)
                    done = False
                    for ci in range(len(routes[ri])):
                        for cj in range(len(routes[rj])):
                            cand = [list(r) for r in routes]
                            cand[ri][ci], cand[rj][cj] = \
                                cand[rj][cj], cand[ri][ci]
                            if all(simulate(r)[0] for r in cand) and \
                                    total_of(cand) < base - 1e-9:
                                routes = cand
                                improved = done = True
                                break
                        if done:
                            break
                    if done:
                        break
                if improved:
                    break
        routes = [r for r in routes if r]
        total = total_of(routes)
        route_cells = H["CellArray"]([
            [np.array([[depot + 1] + [i + 1 for i in r] +
                       [depot + 1]], dtype=float)] for r in routes])
        tbl = np.array([[k + 1, len(r), sum(demand[i] for i in r),
                         simulate(r)[1], simulate(r)[2]]
                        for k, r in enumerate(routes)], dtype=float)
        info = H["StructArray"](
            ["NumRoutes", "NumCustomers", "TotalDistance"],
            [[{"NumRoutes": np.array([[float(len(routes))]]),
               "NumCustomers": np.array([[float(len(customers))]]),
               "TotalDistance": np.array([[float(total)]])}]])
        return H["multi_out"](it, [route_cells,
                                   np.array([[float(total)]]),
                                   tbl, info])

    cat = "جعبه‌ابزار مهندسی صنایع"
    return {
        "vrptw": (vrptw,
            "[routes, total, tbl, info] = vrptw(coords, demand, capacity, windows, service, 'Speed', v, 'Vehicles', k)\n"
            "مسیریابی خودرو با پنجرهٔ زمانی: coords مختصات Nx2 گره‌ها (سطر نخست انبار، یا 'Depot')، demand تقاضای مشتریان، capacity ظرفیت خودرو، windows ماتریس Nx2 [ready due] هر گره با انبار و service زمان خدمت هر مشتری (اسکالر یا بردار؛ پیش‌فرض 0). سرعت پیش‌فرض 1 است و انتظار پیش از ready مجاز است؛ خدمت باید تا due آغاز شود و بازگشت تا due انبار باشد. ساخت با درج سولومون و صیقل با 2-opt و جابه‌جایی و تعویض میان مسیرها؛ 'Vehicles' سقف شمار مسیرهاست. routes سلول مسیرهای [depot ... depot] و tbl سطرهای [route customers load distance returnTime] است. ابتکاری است، دقیق نیست؛ مشتری ناشدنی خطا می‌دهد.\n"
            "مثال: [routes, total] = vrptw([0 0; 1 0; 2 0; 3 0], [1 1 1], 10, [0 100; 0 100; 0 100; 0 100])",
            (-1, 4), cat),
    }
