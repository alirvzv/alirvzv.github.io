"""Phase 888: asynchronous tasks and futures (asyncfutures).

All tasks are submitted at time zero to a pool of workers; each
future is picked up in submission order by the earliest worker to
free up (list scheduling, ties to the lowest worker index).  The
result is the completion order -- the order in which waiting on
the futures one by one would return -- while info keeps every
future's worker, start, finish and wait, so the difference
between submission order and completion order is exact.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vector(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"asyncfutures: {name} بردار عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"asyncfutures: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(f"asyncfutures: {name} بردار ناتهی است")
        arr = arr.ravel()
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"asyncfutures: {name} متناهی است")
        return arr

    def asyncfutures(it, a):
        if len(a) != 2:
            raise EvalError(
                "asyncfutures دو ورودی می‌خواهد: "
                "[order, info] = asyncfutures(durations, workers)")
        durations = vector(a[0], "durations")
        if durations.size > 100000:
            raise EvalError("asyncfutures: وظیفه‌ها بیش از اندازه‌اند")
        if np.any(durations <= 0):
            raise EvalError(
                "asyncfutures: مدت هر وظیفه مثبت است")
        try:
            wv = float(H["scalar"](a[1]))
        except EvalError:
            raise EvalError(
                "asyncfutures: workers عدد صحیح است") from None
        if wv != int(wv) or not 1 <= wv <= 1024:
            raise EvalError(
                "asyncfutures: workers میان 1 و 1024 است")
        workers = int(wv)
        n = durations.size
        free_at = [0.0] * workers
        busy = [0.0] * workers
        start = np.zeros(n)
        finish = np.zeros(n)
        worker_of = np.zeros(n)
        for i, duration in enumerate(durations):
            worker = min(range(workers),
                         key=lambda w: (free_at[w], w))
            start[i] = free_at[worker]
            finish[i] = start[i] + duration
            worker_of[i] = worker + 1
            free_at[worker] = finish[i]
            busy[worker] += duration
        order = sorted(range(n), key=lambda i: (finish[i], i))
        makespan = float(finish.max())
        total = float(durations.sum())
        fields = ["start", "finish", "workerOf", "wait",
                  "makespan", "utilization", "meanWait",
                  "meanTurnaround", "busyPerWorker",
                  "idlePerWorker", "workers", "n"]
        row = {
            "start": np.array([start]),
            "finish": np.array([finish]),
            "workerOf": np.array([worker_of]),
            "wait": np.array([start]),
            "makespan": num(makespan),
            "utilization": num(total / (workers * makespan)),
            "meanWait": num(float(start.mean())),
            "meanTurnaround": num(float(finish.mean())),
            "busyPerWorker": np.array([busy]),
            "idlePerWorker": np.array(
                [[makespan - b for b in busy]]),
            "workers": num(workers),
            "n": num(n),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [np.array([[i + 1 for i in order]], dtype=float),
                 info])

    return {
        "asyncfutures": (
            asyncfutures,
            "[order, info] = asyncfutures(durations, workers)\n"
            "وظیفه‌های ناهمگام و آینده‌ها: همهٔ وظیفه‌ها در زمان "
            "صفر به استخر workers کارگر سپرده می‌شوند و هر آینده "
            "به ترتیب سپردن، نخستین کارگر آزادشده را می‌گیرد "
            "(زمان‌بندی فهرستی؛ تساوی به کارگر کم‌شماره‌تر). order "
            "ترتیب کامل‌شدن آینده‌هاست و info کارگر، آغاز، پایان و "
            "انتظار هر وظیفه، makespan و بهره‌وری استخر را دارد.\n"
            "مثال: [order, info] = asyncfutures([3 1 2 2], 2)",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
