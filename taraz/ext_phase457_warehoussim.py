"""Phase 457: warehouse order picking and packing simulation.

Two FIFO stages: pickers pick an order in travelTime +
lines * timePerLine, then packers pack it in packTime.  The optional
SLA target reports the fraction of orders whose full cycle time
(arrival to packed) meets it.  Utilisations expose which stage is
the bottleneck.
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
            raise EvalError(f"warehoussim: {what} باید عددی باشد") \
                from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"warehoussim: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel()

    def sc(v, what):
        a = vec(v, what)
        if a.size != 1:
            raise EvalError(f"warehoussim: {what} اسکالر است")
        return float(a[0])

    def warehoussim(it, a):
        if not 6 <= len(a) <= 8:
            raise EvalError("warehoussim شش تا هشت ورودی می‌خواهد: "
                            "[trace, info] = warehoussim(arrivals, "
                            "lines, pickers, timePerLine, packers, "
                            "packTime, travelTime, slaTarget)")
        arr = vec(a[0], "arrivals")
        lines = vec(a[1], "lines")
        n = len(arr)
        if len(lines) != n:
            raise EvalError("warehoussim: arrivals و lines هم‌طول‌اند")
        if np.any(arr < 0):
            raise EvalError("warehoussim: زمان ورود سفارش منفی نمی‌شود")
        if np.any(lines < 1) or np.any(lines != np.floor(lines)):
            raise EvalError("warehoussim: شمار قلم هر سفارش عدد صحیح "
                            "مثبت است")
        pickers = sc(a[2], "pickers")
        tpl = sc(a[3], "timePerLine")
        packers = sc(a[4], "packers")
        pack_t = sc(a[5], "packTime")
        travel = sc(a[6], "travelTime") if len(a) >= 7 else 0.0
        sla = sc(a[7], "slaTarget") if len(a) == 8 else None
        if pickers < 1 or pickers != int(pickers):
            raise EvalError("warehoussim: pickers عدد صحیح مثبت است")
        if packers < 1 or packers != int(packers):
            raise EvalError("warehoussim: packers عدد صحیح مثبت است")
        pickers, packers = int(pickers), int(packers)
        if tpl <= 0 or pack_t <= 0:
            raise EvalError("warehoussim: زمان هر قلم و زمان بسته‌بندی "
                            "مثبت است")
        if travel < 0:
            raise EvalError("warehoussim: travelTime منفی نمی‌شود")
        if sla is not None and sla <= 0:
            raise EvalError("warehoussim: slaTarget مثبت است")
        pick_dur = travel + lines * tpl

        pick_start = np.full(n, np.nan)
        pick_end = np.full(n, np.nan)
        pack_start = np.full(n, np.nan)
        pack_end = np.full(n, np.nan)
        heap = []          # (time, seq, order, stage) -1 arr 0 pick 1 pack
        seq = 0
        for j in range(n):
            heapq.heappush(heap, (float(arr[j]), seq, j, -1))
            seq += 1
        pick_q = deque()
        pack_q = deque()
        free_pick = pickers
        free_pack = packers
        while heap:
            t = heap[0][0]
            batch = []
            while heap and heap[0][0] == t:
                batch.append(heapq.heappop(heap))
            for _, _, j, stage in batch:
                if stage == -1:
                    pick_q.append(j)
                elif stage == 0:
                    free_pick += 1
                    pack_q.append(j)
                else:
                    free_pack += 1
            while free_pick > 0 and pick_q:
                j = pick_q.popleft()
                free_pick -= 1
                pick_start[j] = t
                pick_end[j] = t + pick_dur[j]
                heapq.heappush(heap, (float(pick_end[j]), seq, j, 0))
                seq += 1
            while free_pack > 0 and pack_q:
                j = pack_q.popleft()
                free_pack -= 1
                pack_start[j] = t
                pack_end[j] = t + pack_t
                heapq.heappush(heap, (float(pack_end[j]), seq, j, 1))
                seq += 1

        cycle = pack_end - arr
        makespan = float(np.max(pack_end))
        trace = np.column_stack([
            arr, pick_start, pick_end, pack_start, pack_end, cycle,
            pick_start - arr, pack_start - pick_end])
        fields = ["pickerUtilization", "packerUtilization",
                  "meanCycleTime", "maxCycleTime", "meanPickWait",
                  "meanPackWait", "throughput", "slaFraction",
                  "makespan"]
        row = {
            "pickerUtilization": num(np.sum(pick_dur)
                                     / (pickers * makespan)),
            "packerUtilization": num(n * pack_t
                                     / (packers * makespan)),
            "meanCycleTime": num(np.mean(cycle)),
            "maxCycleTime": num(np.max(cycle)),
            "meanPickWait": num(np.mean(pick_start - arr)),
            "meanPackWait": num(np.mean(pack_start - pick_end)),
            "throughput": num(n / makespan),
            "slaFraction": num(np.mean(cycle <= sla))
            if sla is not None else num(np.nan),
            "makespan": num(makespan),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [trace, info])

    return {"warehoussim": (
        warehoussim,
        "[trace, info] = warehoussim(arrivals, lines, pickers, "
        "timePerLine, packers, packTime, travelTime, slaTarget)\n"
        "انبار و برداشت سفارش در دو مرحلهٔ FIFO: برداشت‌گر سفارش را در "
        "travelTime + lines×timePerLine برمی‌دارد و بسته‌بند در "
        "packTime می‌بندد. trace ستون‌های [ورود، شروع برداشت، پایان "
        "برداشت، شروع بسته‌بندی، پایان، زمان چرخه، انتظار برداشت، "
        "انتظار بسته‌بندی] و info بهره‌وری هر مرحله (گلوگاه از همین "
        "خوانده می‌شود)، زمان چرخهٔ میانگین و بیشینه، انتظارها، گذردهی "
        "و سهم سفارش‌هایی که چرخه‌شان به slaTarget می‌رسد را می‌دهد.\n"
        "مثال: [tr, info] = warehoussim([0 0], [2 1], 1, 3, 1, 2, 0, 10)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
