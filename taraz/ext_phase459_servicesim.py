"""Phase 459: priority service network simulation.

Jobs of several classes follow fixed routes through service
stations; at every station the queue is non-preemptive priority by
class (class 1 first, FIFO inside a class, by station-arrival
time).  All events at one instant are applied before services
start, so a high-priority job arriving exactly when a server frees
competes fairly for it.
"""
import heapq


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"servicesim: {what} باید عددی باشد") \
                from None
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"servicesim: {what} ماتریس عددی ناتهی و "
                            "متناهی است")
        return a

    def vec(v, what):
        a = mat(v, what)
        if min(a.shape) != 1:
            raise EvalError(f"servicesim: {what} بردار است")
        return a.ravel()

    def servicesim(it, a):
        if len(a) != 5:
            raise EvalError("servicesim پنج ورودی می‌خواهد: "
                            "[trace, info] = servicesim(arrivals, "
                            "classes, routes, service, servers)")
        arr = vec(a[0], "arrivals")
        cls = vec(a[1], "classes")
        routes = mat(a[2], "routes")
        service = mat(a[3], "service")
        servers = vec(a[4], "servers")
        n = len(arr)
        n_class, stages = routes.shape
        stations = len(servers)
        if len(cls) != n:
            raise EvalError("servicesim: arrivals و classes هم‌طول‌اند")
        if service.shape != (n_class, stations):
            raise EvalError("servicesim: service ماتریس کلاس×ایستگاه "
                            "است")
        if np.any(arr < 0):
            raise EvalError("servicesim: زمان ورود منفی نمی‌شود")
        if np.any(cls < 1) or np.any(cls > n_class) \
                or np.any(cls != np.floor(cls)):
            raise EvalError("servicesim: کلاس هر کار عدد صحیح میان 1 "
                            "و شمار کلاس‌هاست؛ 1 بالاترین اولویت است")
        cls = cls.astype(int) - 1
        if np.any(servers < 1) or np.any(servers != np.floor(servers)):
            raise EvalError("servicesim: servers شمار خدمت‌دهندهٔ هر "
                            "ایستگاه، عدد صحیح مثبت است")
        servers = servers.astype(int)
        if np.any(routes < 0) or np.any(routes > stations) \
                or np.any(routes != np.floor(routes)):
            raise EvalError("servicesim: routes شمارهٔ ایستگاه هر "
                            "مرحله است؛ صفر یعنی پایان مسیر")
        route_list = []
        for c in range(n_class):
            row = [int(x) - 1 for x in routes[c] if x > 0]
            if not row or len(row) != int(np.sum(routes[c] > 0)):
                raise EvalError("servicesim: هر کلاس دست‌کم یک ایستگاه "
                                "دارد و صفرها فقط در پایان مسیرند")
            for st in row:
                if service[c, st] <= 0:
                    raise EvalError("servicesim: زمان خدمت کلاس در "
                                    "ایستگاه‌های مسیرش مثبت است")
            route_list.append(row)
        if np.any(service < 0):
            raise EvalError("servicesim: زمان خدمت منفی نمی‌شود")

        depart = np.full(n, np.nan)
        wait_total = np.zeros(n)
        stage_of = np.zeros(n, dtype=int)
        ready_at = np.zeros(n)
        busy_time = np.zeros(stations)
        queues = [[] for _ in range(stations)]  # (class, ready, job)
        free = servers.copy()
        heap = []          # (time, seq, job, kind) 0=arrive 1=complete
        seq = 0
        for j in range(n):
            heapq.heappush(heap, (float(arr[j]), seq, j, 0))
            seq += 1
        while heap:
            t = heap[0][0]
            batch = []
            while heap and heap[0][0] == t:
                batch.append(heapq.heappop(heap))
            for _, _, j, kind in batch:
                route = route_list[cls[j]]
                if kind == 1:
                    st = route[stage_of[j]]
                    free[st] += 1
                    stage_of[j] += 1
                    if stage_of[j] >= len(route):
                        depart[j] = t
                        continue
                st = route[stage_of[j]]
                ready_at[j] = t
                heapq.heappush(queues[st], (cls[j], t, j))
            for st in range(stations):
                while free[st] > 0 and queues[st]:
                    _, ready, j = heapq.heappop(queues[st])
                    free[st] -= 1
                    wait_total[j] += t - ready
                    dur = float(service[cls[j], st])
                    busy_time[st] += dur
                    heapq.heappush(heap, (t + dur, seq, j, 1))
                    seq += 1

        flow = depart - arr
        makespan = float(np.max(depart))
        util = busy_time / (servers * makespan)
        mean_flow = [float(np.mean(flow[cls == c]))
                     if np.any(cls == c) else np.nan
                     for c in range(n_class)]
        mean_wait = [float(np.mean(wait_total[cls == c]))
                     if np.any(cls == c) else np.nan
                     for c in range(n_class)]
        trace = np.column_stack([arr, cls + 1, depart, flow,
                                 wait_total])
        fields = ["stationUtilization", "meanFlowByClass",
                  "meanWaitByClass", "meanFlowTime", "throughput",
                  "makespan", "bottleneck"]
        row = {
            "stationUtilization": util.reshape(1, -1),
            "meanFlowByClass": np.array([mean_flow]),
            "meanWaitByClass": np.array([mean_wait]),
            "meanFlowTime": num(np.mean(flow)),
            "throughput": num(n / makespan),
            "makespan": num(makespan),
            "bottleneck": num(int(np.argmax(util)) + 1),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [trace, info])

    return {"servicesim": (
        servicesim,
        "[trace, info] = servicesim(arrivals, classes, routes, "
        "service, servers)\n"
        "شبکهٔ خدمت با اولویت: هر کلاس مسیر ثابتی از ایستگاه‌ها دارد "
        "(سطر routes هر کلاس، صفر یعنی پایان مسیر) و service زمان خدمت "
        "کلاس×ایستگاه و servers شمار خدمت‌دهندهٔ هر ایستگاه است. صف هر "
        "ایستگاه اولویت‌دار بی‌قطع است: کلاس 1 نخست و درون کلاس FIFO "
        "بر پایهٔ زمان رسیدن به ایستگاه. trace ستون‌های [ورود، کلاس، "
        "خروج، زمان جریان، انتظار کل] و info بهره‌وری ایستگاه‌ها، "
        "جریان و انتظار میانگین هر کلاس، گذردهی و ایستگاه گلوگاه را "
        "می‌دهد.\n"
        "مثال: [tr, info] = servicesim([0 0], [2 1], [1 2; 1 2], "
        "[2 3; 4 1], [1 1])",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
