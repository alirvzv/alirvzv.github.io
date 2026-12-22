"""Phase 455: port simulation - berths and cranes seized together.

A ship needs one berth and its assigned cranes at the same time;
unloading takes containers / (cranes * rate).  The berthing queue is
strict FIFO: if the head ship cannot get its cranes, no later ship
jumps ahead of it (head-of-line blocking), which is exactly the
congestion effect a port planner has to see.
"""
import heapq
from collections import deque


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"ports_sim: {what} باید عددی باشد") \
                from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"ports_sim: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel()

    def sc(v, what):
        a = vec(v, what)
        if a.size != 1:
            raise EvalError(f"ports_sim: {what} اسکالر است")
        return float(a[0])

    def ports_sim(it, a):
        if not 5 <= len(a) <= 6:
            raise EvalError("ports_sim پنج یا شش ورودی می‌خواهد: "
                            "[trace, info] = ports_sim(arrivals, "
                            "containers, berths, cranes, rate, "
                            "cranesPerShip)")
        arr = vec(a[0], "arrivals")
        boxes = vec(a[1], "containers")
        n = len(arr)
        if len(boxes) != n:
            raise EvalError("ports_sim: arrivals و containers "
                            "هم‌طول‌اند")
        if np.any(arr < 0):
            raise EvalError("ports_sim: زمان ورود منفی نمی‌شود")
        if np.any(boxes <= 0):
            raise EvalError("ports_sim: شمار کانتینر مثبت است")
        berths = sc(a[2], "berths")
        cranes = sc(a[3], "cranes")
        rate = sc(a[4], "rate")
        if berths < 1 or berths != int(berths):
            raise EvalError("ports_sim: berths عدد صحیح مثبت است")
        if cranes < 1 or cranes != int(cranes):
            raise EvalError("ports_sim: cranes عدد صحیح مثبت است")
        berths, cranes = int(berths), int(cranes)
        if rate <= 0:
            raise EvalError("ports_sim: rate (کانتینر بر جرثقیل بر "
                            "واحد زمان) مثبت است")
        if len(a) == 6:
            per = vec(a[5], "cranesPerShip")
            if per.size == 1:
                per = np.full(n, per[0])
            elif len(per) != n:
                raise EvalError("ports_sim: cranesPerShip اسکالر یا "
                                "هم‌طول کشتی‌هاست")
        else:
            per = np.ones(n)
        if np.any(per < 1) or np.any(per != np.floor(per)) \
                or np.any(per > cranes):
            raise EvalError("ports_sim: جرثقیل هر کشتی عدد صحیح میان "
                            "1 و شمار کل جرثقیل‌هاست")
        per = per.astype(int)
        duration = boxes / (per * rate)

        start = np.full(n, np.nan)
        depart = np.full(n, np.nan)
        heap = []              # (time, kind, seq, ship) 0=depart 1=arr
        for j in range(n):
            heapq.heappush(heap, (float(arr[j]), 1, j, j))
        seq = n
        queue = deque()
        free_berths = berths
        free_cranes = cranes
        while heap:
            t = heap[0][0]
            batch = []
            while heap and heap[0][0] == t:
                batch.append(heapq.heappop(heap))
            for _, kind, _, j in batch:
                if kind == 0:
                    free_berths += 1
                    free_cranes += per[j]
                else:
                    queue.append(j)
            while queue:
                j = queue[0]
                if free_berths < 1 or free_cranes < per[j]:
                    break
                queue.popleft()
                free_berths -= 1
                free_cranes -= per[j]
                start[j] = t
                depart[j] = t + duration[j]
                heapq.heappush(heap, (float(depart[j]), 0, seq, j))
                seq += 1

        wait = start - arr
        turnaround = depart - arr
        makespan = float(np.max(depart))
        trace = np.column_stack([arr, start, depart, wait, turnaround,
                                 boxes, per])
        fields = ["berthUtilization", "craneUtilization", "meanWait",
                  "maxWait", "meanTurnaround", "makespan",
                  "throughput", "containerThroughput"]
        row = {
            "berthUtilization": num(np.sum(duration)
                                    / (berths * makespan)),
            "craneUtilization": num(np.sum(per * duration)
                                    / (cranes * makespan)),
            "meanWait": num(np.mean(wait)),
            "maxWait": num(np.max(wait)),
            "meanTurnaround": num(np.mean(turnaround)),
            "makespan": num(makespan),
            "throughput": num(n / makespan),
            "containerThroughput": num(np.sum(boxes) / makespan),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [trace, info])

    return {"ports_sim": (
        ports_sim,
        "[trace, info] = ports_sim(arrivals, containers, berths, "
        "cranes, rate, cranesPerShip)\n"
        "بندر با اسکله و جرثقیل: هر کشتی یک اسکله و جرثقیل‌هایش را "
        "هم‌زمان می‌گیرد و تخلیه‌اش containers/(cranes×rate) طول "
        "می‌کشد؛ cranesPerShip اسکالر یا بردار هر کشتی است. صف پهلوگیری "
        "FIFO سخت‌گیر است: کشتی سر صف که جرثقیلش جور نشود راه کشتی‌های "
        "پشت سرش را هم می‌بندد (انسداد سر صف). trace ستون‌های [ورود، "
        "پهلوگیری، خروج، انتظار، گردش، کانتینر، جرثقیل] و info "
        "بهره‌وری اسکله و جرثقیل، انتظار و گردش میانگین، گذردهی کشتی و "
        "کانتینر را می‌دهد.\n"
        "مثال: [tr, info] = ports_sim([0 0 0], [100 100 100], 2, 2, 10)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
