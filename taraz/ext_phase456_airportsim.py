"""Phase 456: airport simulation - shared runway and gates.

Each flight lands on a runway, occupies a gate for its turnaround,
then takes off from the same runway pool.  Landing and takeoff
queues compete for runways by ready time; a takeoff wins a tie
against a landing (departures first).  Gate queues are FIFO.  A
flight that lands while every gate is busy waits clear of the
runway, so gate shortage shows up as gate wait, not runway blockage.
"""
import heapq


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"airportsim: {what} باید عددی باشد") \
                from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"airportsim: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel()

    def sc(v, what):
        a = vec(v, what)
        if a.size != 1:
            raise EvalError(f"airportsim: {what} اسکالر است")
        return float(a[0])

    def airportsim(it, a):
        if not 2 <= len(a) <= 6:
            raise EvalError("airportsim دو تا شش ورودی می‌خواهد: "
                            "[trace, info] = airportsim(arrivals, "
                            "gateTimes, runways, gates, landingTime, "
                            "takeoffTime)")
        arr = vec(a[0], "arrivals")
        gate_t = vec(a[1], "gateTimes")
        n = len(arr)
        if len(gate_t) != n:
            raise EvalError("airportsim: arrivals و gateTimes "
                            "هم‌طول‌اند")
        if np.any(arr < 0):
            raise EvalError("airportsim: زمان ورود منفی نمی‌شود")
        if np.any(gate_t <= 0):
            raise EvalError("airportsim: زمان گیت (گردش هواپیما) مثبت "
                            "است")
        runways = sc(a[2], "runways") if len(a) >= 3 else 1.0
        gates = sc(a[3], "gates") if len(a) >= 4 else 1.0
        land_t = sc(a[4], "landingTime") if len(a) >= 5 else 1.0
        take_t = sc(a[5], "takeoffTime") if len(a) >= 6 else 1.0
        if runways < 1 or runways != int(runways):
            raise EvalError("airportsim: runways عدد صحیح مثبت است")
        if gates < 1 or gates != int(gates):
            raise EvalError("airportsim: gates عدد صحیح مثبت است")
        runways, gates = int(runways), int(gates)
        if land_t < 0 or take_t < 0:
            raise EvalError("airportsim: زمان فرود و برخاست منفی "
                            "نمی‌شود")

        # stage 0 land, 1 gate, 2 takeoff; times[flight, stage, 0/1]
        times = np.full((n, 3, 2), np.nan)
        durations = [np.full(n, land_t), gate_t, np.full(n, take_t)]
        heap = []          # (time, seq, flight, stage) stage -1=arrival
        seq = 0
        for j in range(n):
            heapq.heappush(heap, (float(arr[j]), seq, j, -1))
            seq += 1
        runway_q = []      # (ready, tie, flight, stage); tie 0=takeoff
        gate_q = []        # (ready, flight)
        free_runway = runways
        free_gate = gates
        while heap:
            t = heap[0][0]
            while heap and heap[0][0] == t:
                batch = []
                while heap and heap[0][0] == t:
                    batch.append(heapq.heappop(heap))
                for _, _, j, stage in batch:
                    if stage == -1:
                        heapq.heappush(runway_q, (t, 1, j, 0))
                    elif stage == 0:
                        free_runway += 1
                        heapq.heappush(gate_q, (t, j))
                    elif stage == 1:
                        free_gate += 1
                        heapq.heappush(runway_q, (t, 0, j, 2))
                    else:
                        free_runway += 1
                while free_gate > 0 and gate_q:
                    _, j = heapq.heappop(gate_q)
                    free_gate -= 1
                    times[j, 1] = [t, t + gate_t[j]]
                    heapq.heappush(heap, (t + float(gate_t[j]), seq,
                                          j, 1))
                    seq += 1
                while free_runway > 0 and runway_q:
                    _, _, j, stage = heapq.heappop(runway_q)
                    free_runway -= 1
                    dur = durations[stage][j]
                    times[j, stage] = [t, t + dur]
                    heapq.heappush(heap, (t + float(dur), seq, j,
                                          stage))
                    seq += 1

        depart = times[:, 2, 1]
        ideal = arr + land_t + gate_t + take_t
        delay = depart - ideal
        gate_wait = times[:, 1, 0] - times[:, 0, 1]
        makespan = float(np.max(depart))
        trace = np.column_stack([
            arr, times[:, 0, 0], times[:, 0, 1], times[:, 1, 0],
            times[:, 1, 1], times[:, 2, 0], depart, delay])
        fields = ["runwayUtilization", "gateUtilization", "meanDelay",
                  "maxDelay", "meanGateWait", "meanTurnaround",
                  "makespan", "throughput"]
        row = {
            "runwayUtilization": num(n * (land_t + take_t)
                                     / (runways * makespan)),
            "gateUtilization": num(np.sum(gate_t)
                                   / (gates * makespan)),
            "meanDelay": num(np.mean(delay)),
            "maxDelay": num(np.max(delay)),
            "meanGateWait": num(np.mean(gate_wait)),
            "meanTurnaround": num(np.mean(depart - arr)),
            "makespan": num(makespan),
            "throughput": num(n / makespan),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [trace, info])

    return {"airportsim": (
        airportsim,
        "[trace, info] = airportsim(arrivals, gateTimes, runways, "
        "gates, landingTime, takeoffTime)\n"
        "فرودگاه با باند و گیت: هر پرواز روی باند فرود می‌آید، به "
        "اندازهٔ gateTimes گیت را می‌گیرد و از همان باندها برمی‌خیزد؛ "
        "صف فرود و برخاست بر سر باند بر پایهٔ زمان آماده‌شدن رقابت "
        "می‌کنند و در تساوی برخاست مقدم است. پروازی که گیت خالی نیابد "
        "بیرون باند منتظر می‌ماند. trace ستون‌های [ورود، شروع فرود، "
        "پایان فرود، شروع گیت، پایان گیت، شروع برخاست، خروج، تأخیر "
        "نسبت به حالت بی‌صف] و info بهره‌وری باند و گیت، تأخیر و "
        "انتظار گیت میانگین و گذردهی را می‌دهد.\n"
        "مثال: [tr, info] = airportsim([0 0], [10 10], 1, 1, 2, 2)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
