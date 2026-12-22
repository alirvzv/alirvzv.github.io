"""Phase 447: factory flow-line simulation with breakdowns.

Serial machines, FIFO, unlimited buffers.  Processing times are a
per-machine vector (same for every job) or a jobs-by-machines matrix.
Breakdowns strike only while a machine is processing: time to failure
is exponential with mean mtbf (0 disables failures), repair is
exponential with mean mttr, and processing resumes where it stopped
(preempt-resume).  All randomness comes from the seed.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"factorysim: {what} باید عددی باشد") \
                from None
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"factorysim: {what} ماتریس عددی ناتهی و "
                            "متناهی است")
        return a

    def sc(v, what):
        a = mat(v, what)
        if a.size != 1:
            raise EvalError(f"factorysim: {what} اسکالر است")
        return float(a.ravel()[0])

    def factorysim(it, a):
        if not 2 <= len(a) <= 5:
            raise EvalError("factorysim دو تا پنج ورودی می‌خواهد: "
                            "[done, info] = factorysim(nJobs, proc, "
                            "mtbf, mttr, seed)")
        n = sc(a[0], "nJobs")
        if n < 1 or n != int(n) or n > 100000:
            raise EvalError("factorysim: nJobs عدد صحیح میان 1 و "
                            "100000 است")
        n = int(n)
        proc = mat(a[1], "proc")
        if np.any(proc <= 0):
            raise EvalError("factorysim: زمان پردازش مثبت است")
        if min(proc.shape) == 1:
            proc = np.tile(proc.ravel(), (n, 1))
        elif proc.shape[0] != n:
            raise EvalError("factorysim: proc یا بردار زمان هر ماشین "
                            "است یا ماتریس کار×ماشین")
        machines = proc.shape[1]
        mtbf = sc(a[2], "mtbf") if len(a) >= 3 else 0.0
        mttr = sc(a[3], "mttr") if len(a) >= 4 else 0.0
        seed = sc(a[4], "seed") if len(a) >= 5 else 1.0
        if mtbf < 0 or mttr < 0:
            raise EvalError("factorysim: mtbf و mttr منفی نمی‌شوند؛ "
                            "mtbf صفر یعنی بدون خرابی")
        if seed < 0 or seed != int(seed):
            raise EvalError("factorysim: seed عدد صحیح نامنفی است")
        rng = np.random.default_rng(int(seed))

        release = np.zeros(n)          # when each job reaches machine
        busy = np.zeros(machines)
        downtime = np.zeros(machines)
        breaks = np.zeros(machines, dtype=int)
        for m in range(machines):
            free = 0.0
            done = np.zeros(n)
            for j in range(n):
                t = max(release[j], free)
                remaining = float(proc[j, m])
                while remaining > 0:
                    if mtbf > 0:
                        ttf = rng.exponential(mtbf)
                    else:
                        ttf = np.inf
                    if ttf >= remaining:
                        busy[m] += remaining
                        t += remaining
                        remaining = 0.0
                    else:
                        busy[m] += ttf
                        t += ttf
                        remaining -= ttf
                        repair = rng.exponential(mttr) \
                            if mttr > 0 else 0.0
                        downtime[m] += repair
                        breaks[m] += 1
                        t += repair
                done[j] = t
                free = t
            release = done
        makespan = float(release[-1]) if n else 0.0
        fields = ["makespan", "throughput", "utilization",
                  "breakdowns", "downtime", "meanFlowTime", "meanWIP",
                  "machines"]
        row = {
            "makespan": num(makespan),
            "throughput": num(n / makespan),
            "utilization": (busy / makespan).reshape(1, -1),
            "breakdowns": breaks.reshape(1, -1).astype(float),
            "downtime": downtime.reshape(1, -1),
            "meanFlowTime": num(np.mean(release)),
            "meanWIP": num(np.sum(release) / makespan),
            "machines": num(machines),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [release.reshape(-1, 1), info])

    return {"factorysim": (
        factorysim,
        "[done, info] = factorysim(nJobs, proc, mtbf, mttr, seed)\n"
        "شبیه‌سازی خط تولید کارخانه: ماشین‌های سری با صف FIFO و بافر "
        "نامحدود؛ proc بردار زمان پردازش هر ماشین یا ماتریس کار×ماشین "
        "است. خرابی فقط هنگام پردازش رخ می‌دهد (زمان تا خرابی نمایی با "
        "میانگین mtbf، صفر یعنی بدون خرابی)، تعمیر نمایی با میانگین "
        "mttr است و پردازش از همان‌جا ادامه می‌یابد. done زمان پایان "
        "هر کار و info دامنهٔ زمانی، گذردهی، بهره‌وری، شمار خرابی و "
        "توقف هر ماشین، میانگین زمان جریان و میانگین کار در جریان را "
        "می‌دهد؛ همهٔ تصادف از seed می‌آید.\n"
        "مثال: [done, info] = factorysim(3, [2 3])",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
