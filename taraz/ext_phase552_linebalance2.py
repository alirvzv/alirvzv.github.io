"""Phase 552: linebalance2 -- assembly line balancing with zoning.

Ranked positional weight (RPW) assignment under a cycle time and a
precedence matrix (P(i,j) = 1 means task i before task j).  A zone
vector adds positive zoning: tasks sharing a positive zone id must
sit in the same station (merged into one supernode; 0 = free).
Ready groups are taken in RPW order and placed at the earliest
station at or after their predecessors that still fits the cycle.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, what):
        a = H["as_array"](v) if not isinstance(v, str) else None
        if a is None or not isinstance(a, np.ndarray) \
                or np.iscomplexobj(a) or a.size == 0 \
                or min(a.shape) != 1:
            raise EvalError(
                f"linebalance2: {what} باید بردار حقیقی باشد")
        x = np.asarray(a, dtype=float).ravel()
        if not np.all(np.isfinite(x)):
            raise EvalError(f"linebalance2: {what} باید متناهی باشد")
        return x

    def linebalance2(it, a):
        if len(a) not in (3, 4):
            raise EvalError(
                "linebalance2 سه یا چهار ورودی می‌خواهد: "
                "[assign, info] = linebalance2(taskTimes, precedence, "
                "cycleTime, zones)")
        times = vec(a[0], "زمان وظیفه‌ها")
        n = len(times)
        prec_a = H["as_array"](a[1]) if not isinstance(a[1], str) \
            else None
        if prec_a is None or not isinstance(prec_a, np.ndarray) \
                or prec_a.shape != (n, n) or np.iscomplexobj(prec_a):
            raise EvalError(
                "linebalance2: precedence ماتریس n در n است و "
                "P(i,j)=1 یعنی وظیفهٔ i پیش از j")
        prec = np.asarray(prec_a, dtype=float)
        cycle = vec(a[2], "زمان چرخه")
        if cycle.size != 1:
            raise EvalError("linebalance2: زمان چرخه اسکالر است")
        cycle = float(cycle[0])
        zones = vec(a[3], "منطقه‌ها") if len(a) == 4 \
            else np.zeros(n)
        if len(zones) != n or np.any(zones < 0) \
                or np.any(zones != np.floor(zones)):
            raise EvalError(
                "linebalance2: zones بردار صحیح نامنفی هم‌طول "
                "وظیفه‌هاست؛ صفر یعنی آزاد")
        if np.any(times <= 0) or cycle <= 0:
            raise EvalError(
                "linebalance2: زمان وظیفه و چرخه مثبت‌اند")
        if np.any((prec != 0) & (prec != 1)) \
                or np.any(np.diag(prec) != 0):
            raise EvalError(
                "linebalance2: precedence فقط صفر و یک و قطرش صفر است")
        if np.any(times > cycle):
            raise EvalError(
                "linebalance2: وظیفه‌ای از زمان چرخه بلندتر است؛ "
                "خط با این چرخه شدنی نیست")

        # Merge positive zones into supernodes.
        groups = []
        seen = {}
        for i in range(n):
            z = int(zones[i])
            if z > 0 and z in seen:
                groups[seen[z]].append(i)
            else:
                if z > 0:
                    seen[z] = len(groups)
                groups.append([i])
        g = len(groups)
        group_of = np.zeros(n, dtype=int)
        for gi, members in enumerate(groups):
            for i in members:
                group_of[i] = gi
        gtime = np.array([np.sum(times[m]) for m in groups])
        if np.any(gtime > cycle):
            raise EvalError(
                "linebalance2: مجموع یک منطقه از زمان چرخه بیشتر "
                "است؛ منطقه‌بندی شدنی نیست")
        gprec = np.zeros((g, g))
        for i in range(n):
            for j in range(n):
                if prec[i, j] and group_of[i] != group_of[j]:
                    gprec[group_of[i], group_of[j]] = 1
        # Transitive successors for RPW, with cycle detection.
        succ = gprec.copy()
        for _ in range(g):
            succ = ((succ + succ @ gprec) > 0).astype(float)
        if np.any(np.diag(succ) > 0):
            raise EvalError(
                "linebalance2: پیش‌نیازی دور دارد؛ گراف باید DAG باشد")
        rpw = gtime + succ @ gtime

        preds = [set(np.nonzero(gprec[:, j])[0]) for j in range(g)]
        done = set()
        station_of_group = np.zeros(g, dtype=int)
        loads = []
        while len(done) < g:
            ready = [j for j in range(g)
                     if j not in done and preds[j] <= done]
            if not ready:
                raise EvalError(
                    "linebalance2: پیش‌نیازی دور دارد")
            j = max(ready, key=lambda t: (rpw[t], -t))
            earliest = max([station_of_group[p] for p in preds[j]],
                           default=1)
            placed = None
            for s in range(earliest, len(loads) + 1):
                if loads[s - 1] + gtime[j] <= cycle + 1e-12:
                    placed = s
                    break
            if placed is None:
                loads.append(0.0)
                placed = len(loads)
            loads[placed - 1] += gtime[j]
            station_of_group[j] = placed
            done.add(j)

        assign = station_of_group[group_of].astype(float)
        loads = np.array(loads)
        stations = len(loads)
        total = float(np.sum(times))
        fields = ["stations", "stationLoads", "idleTimes",
                  "efficiency", "balanceDelay", "smoothnessIndex",
                  "theoreticalMinStations", "cycleTime"]
        row = {
            "stations": num(stations),
            "stationLoads": loads.reshape(1, -1),
            "idleTimes": (cycle - loads).reshape(1, -1),
            "efficiency": num(total / (stations * cycle)),
            "balanceDelay": num(1 - total / (stations * cycle)),
            "smoothnessIndex": num(math.sqrt(
                float(np.sum((np.max(loads) - loads) ** 2)))),
            "theoreticalMinStations": num(
                math.ceil(total / cycle - 1e-12)),
            "cycleTime": num(cycle),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [assign.reshape(1, -1), info])

    return {"linebalance2": (
        linebalance2,
        "[assign, info] = linebalance2(taskTimes, precedence, "
        "cycleTime, zones)\n"
        "بالانس خط مونتاژ با منطقه‌بندی: تخصیص با وزن موقعیتی "
        "رتبه‌ای (RPW) زیر زمان چرخه و ماتریس پیش‌نیازی precedence "
        "(P(i,j)=1 یعنی i پیش از j)؛ وظیفه‌های هم‌منطقه در zones "
        "(شناسهٔ مثبت یکسان، صفر آزاد) باید در یک ایستگاه بنشینند. "
        "assign ایستگاه هر وظیفه و info شمار ایستگاه، بار و بیکاری "
        "هر ایستگاه، بهره‌وری، تأخیر بالانس و شاخص همواری را می‌دهد.\n"
        "مثال: P = [0 1 1 0 0; 0 0 0 1 0; 0 0 0 1 0; 0 0 0 0 1; "
        "0 0 0 0 0]; [assign, info] = linebalance2([5 3 4 2 6], P, "
        "10, [0 0 1 1 0])",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
