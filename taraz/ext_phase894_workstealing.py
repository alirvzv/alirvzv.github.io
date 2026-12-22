"""Phase 894: work stealing (workstealing).

Discrete-event work-stealing scheduler: tasks start in balanced
contiguous chunks on per-worker deques; a worker pops its own
deque from the back (LIFO, cache-hot) and, when empty, steals
the oldest task from the front of the victim holding the most
queued work (ties to the lowest worker index).  Time jumps from
completion to completion, so the schedule, every steal and the
makespan are exact, and info contrasts them with the static
no-stealing makespan and the lower bound.
"""
from collections import deque


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def workstealing(it, a):
        if len(a) != 2:
            raise EvalError(
                "workstealing دو ورودی می‌خواهد: "
                "[makespan, info] = workstealing(durations, "
                "workers)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("workstealing: durations بردار عددی "
                            "است")
        arr = H["as_array"](a[0])
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(
                    "workstealing: durations مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(
                "workstealing: durations بردار ناتهی است")
        durations = arr.ravel()
        if not np.all(np.isfinite(durations)):
            raise EvalError("workstealing: durations متناهی است")
        if np.any(durations <= 0):
            raise EvalError("workstealing: مدت هر وظیفه مثبت است")
        if durations.size > 100000:
            raise EvalError("workstealing: وظیفه‌ها بیش از اندازه‌اند")
        try:
            wv = float(H["scalar"](a[1]))
        except EvalError:
            raise EvalError(
                "workstealing: workers عدد صحیح است") from None
        n = durations.size
        if wv != int(wv) or not 1 <= wv <= n:
            raise EvalError(
                "workstealing: workers میان 1 و شمار وظیفه‌هاست")
        workers = int(wv)
        base, extra = divmod(n, workers)
        sizes = [base + 1 if i < extra else base
                 for i in range(workers)]
        deques = []
        start_idx = 0
        static_makespan = 0.0
        for size in sizes:
            deques.append(deque(range(start_idx, start_idx + size)))
            static_makespan = max(
                static_makespan,
                float(durations[start_idx:start_idx + size].sum()))
            start_idx += size
        worker_of = np.zeros(n)
        start = np.zeros(n)
        finish = np.zeros(n)
        busy = [0.0] * workers
        steal_log = []
        running = {}  # worker -> finish time
        time = 0.0

        def assign(worker, task):
            worker_of[task] = worker + 1
            start[task] = time
            finish[task] = time + durations[task]
            busy[worker] += durations[task]
            running[worker] = finish[task]

        for worker in range(workers):
            if deques[worker]:
                assign(worker, deques[worker].pop())
        completed = 0
        while completed < n:
            time = min(running.values())
            freed = [w for w, f in running.items() if f == time]
            for worker in freed:
                del running[worker]
                completed += 1
            for worker in sorted(freed):
                if deques[worker]:
                    assign(worker, deques[worker].pop())
                    continue
                victims = [w for w in range(workers)
                           if w != worker and deques[w]]
                if victims:
                    victim = max(
                        victims,
                        key=lambda w: (
                            sum(durations[t] for t in deques[w]),
                            -w))
                    task = deques[victim].popleft()
                    steal_log.append(
                        [time, worker + 1, victim + 1, task + 1])
                    assign(worker, task)
        makespan = float(finish.max())
        total = float(durations.sum())
        lower_bound = max(total / workers,
                          float(durations.max()))
        fields = ["workerOf", "start", "finish", "steals",
                  "stealLog", "busyPerWorker", "idlePerWorker",
                  "utilization", "lowerBound", "staticMakespan",
                  "speedupVsStatic", "workers", "n"]
        row = {
            "workerOf": np.array([worker_of]),
            "start": np.array([start]),
            "finish": np.array([finish]),
            "steals": num(len(steal_log)),
            "stealLog": np.array(steal_log, dtype=float)
            if steal_log else np.zeros((0, 4)),
            "busyPerWorker": np.array([busy]),
            "idlePerWorker": np.array(
                [[makespan - b for b in busy]]),
            "utilization": num(total / (workers * makespan)),
            "lowerBound": num(lower_bound),
            "staticMakespan": num(static_makespan),
            "speedupVsStatic": num(static_makespan / makespan),
            "workers": num(workers),
            "n": num(n),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(makespan), info])

    return {
        "workstealing": (
            workstealing,
            "[makespan, info] = workstealing(durations, workers)\n"
            "سرقت کار با شبیه‌سازی رویداد گسسته: وظیفه‌ها در "
            "تکه‌های متوازن روی deque هر کارگر می‌نشینند؛ کارگر از "
            "ته deque خودش برمی‌دارد (LIFO) و چون خالی شد، کهن‌ترین "
            "وظیفه را از سر deque قربانیِ پرکارترین صف می‌دزدد "
            "(تساوی به کارگر کم‌شماره‌تر). زمان از پایانی به پایان "
            "دیگر می‌پرد، پس زمان‌بندی و هر سرقت دقیق است و info "
            "آن را با makespan ایستای بی‌سرقت و کران پایین "
            "می‌سنجد؛ stealLog سطرهای [زمان دزد قربانی وظیفه] "
            "است.\n"
            "مثال: [makespan, info] = "
            "workstealing([1 1 1 9 1 1 1 1], 2)",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
