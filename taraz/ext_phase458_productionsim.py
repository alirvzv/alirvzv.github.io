"""Phase 458: production line with finite buffers and blocking.

Serial machines, FIFO, blocking-after-service: a machine that
finishes a job while the downstream buffer is full (and the next
machine is busy) holds the job and cannot start another - the
blocked time is reported per machine, so the cost of a small buffer
is measured, not guessed.  Buffer capacity counts jobs waiting for
the next machine, not the job in service there; capacity 0 means
direct hand-off only.
"""
import heapq
from collections import deque


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"productionsim: {what} باید عددی باشد") \
                from None
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"productionsim: {what} ماتریس عددی ناتهی "
                            "و متناهی است")
        return a

    def productionsim(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError("productionsim دو یا سه ورودی می‌خواهد: "
                            "[done, info] = productionsim(nJobs, "
                            "proc, buffers)")
        nj = mat(a[0], "nJobs")
        if nj.size != 1:
            raise EvalError("productionsim: nJobs اسکالر است")
        n = float(nj.ravel()[0])
        if n < 1 or n != int(n) or n > 100000:
            raise EvalError("productionsim: nJobs عدد صحیح میان 1 و "
                            "100000 است")
        n = int(n)
        proc = mat(a[1], "proc")
        if np.any(proc <= 0):
            raise EvalError("productionsim: زمان پردازش مثبت است")
        if min(proc.shape) == 1:
            proc = np.tile(proc.ravel(), (n, 1))
        elif proc.shape[0] != n:
            raise EvalError("productionsim: proc بردار زمان هر ماشین "
                            "یا ماتریس کار×ماشین است")
        machines = proc.shape[1]
        if len(a) == 3:
            buf = mat(a[2], "buffers")
            if min(buf.shape) != 1:
                raise EvalError("productionsim: buffers بردار ظرفیت "
                                "بافر میان ماشین‌هاست")
            buf = buf.ravel()
            if buf.size == 1 and machines > 1:
                buf = np.full(machines - 1, buf[0])
            elif len(buf) != max(machines - 1, 1):
                raise EvalError("productionsim: buffers اسکالر یا "
                                "هم‌طول فاصلهٔ ماشین‌هاست")
        else:
            buf = np.zeros(max(machines - 1, 1))
        if np.any(buf < 0) or np.any(buf != np.floor(buf)):
            raise EvalError("productionsim: ظرفیت بافر عدد صحیح نامنفی "
                            "است؛ صفر یعنی تحویل مستقیم")
        buf = buf.astype(int)

        queues = [deque(range(n))] + [deque()
                                      for _ in range(machines - 1)]
        status = ["idle"] * machines   # idle | busy | blocked
        holding = [-1] * machines
        blocked_since = [0.0] * machines
        busy_time = np.zeros(machines)
        blocked_time = np.zeros(machines)
        max_buf = np.zeros(max(machines - 1, 1), dtype=int)
        done = np.full(n, np.nan)
        heap = []                      # (time, seq, machine)
        seq = 0

        def start(m, j, t):
            nonlocal seq
            status[m] = "busy"
            holding[m] = j
            busy_time[m] += proc[j, m]
            heapq.heappush(heap, (t + float(proc[j, m]), seq, m))
            seq += 1

        def settle(t):
            changed = True
            while changed:
                changed = False
                for m in range(machines):
                    if status[m] == "idle" and queues[m]:
                        start(m, queues[m].popleft(), t)
                        changed = True
                for m in range(machines - 1):
                    if status[m] != "blocked":
                        continue
                    j = holding[m]
                    if status[m + 1] == "idle" \
                            and not queues[m + 1]:
                        blocked_time[m] += t - blocked_since[m]
                        status[m] = "idle"
                        holding[m] = -1
                        start(m + 1, j, t)
                        changed = True
                    elif len(queues[m + 1]) < buf[m]:
                        blocked_time[m] += t - blocked_since[m]
                        status[m] = "idle"
                        holding[m] = -1
                        queues[m + 1].append(j)
                        max_buf[m] = max(max_buf[m],
                                         len(queues[m + 1]))
                        changed = True

        settle(0.0)
        while heap:
            t, _, m = heapq.heappop(heap)
            j = holding[m]
            holding[m] = -1
            if m == machines - 1:
                done[j] = t
                status[m] = "idle"
            elif status[m + 1] == "idle" and not queues[m + 1]:
                status[m] = "idle"
                start(m + 1, j, t)
            elif len(queues[m + 1]) < buf[m]:
                status[m] = "idle"
                queues[m + 1].append(j)
                max_buf[m] = max(max_buf[m], len(queues[m + 1]))
            else:
                status[m] = "blocked"
                holding[m] = j
                blocked_since[m] = t
            settle(t)

        makespan = float(done[-1])
        fields = ["makespan", "throughput", "utilization",
                  "blockedTime", "blockedFraction", "maxBuffer",
                  "meanFlowTime", "meanWIP"]
        row = {
            "makespan": num(makespan),
            "throughput": num(n / makespan),
            "utilization": (busy_time / makespan).reshape(1, -1),
            "blockedTime": blocked_time.reshape(1, -1),
            "blockedFraction": (blocked_time / makespan)
            .reshape(1, -1),
            "maxBuffer": max_buf.reshape(1, -1).astype(float),
            "meanFlowTime": num(np.mean(done)),
            "meanWIP": num(np.sum(done) / makespan),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [done.reshape(-1, 1), info])

    return {"productionsim": (
        productionsim,
        "[done, info] = productionsim(nJobs, proc, buffers)\n"
        "خط تولید با بافر محدود و انسداد پس از خدمت: ماشین‌های سری "
        "FIFO؛ proc بردار زمان هر ماشین یا ماتریس کار×ماشین و buffers "
        "ظرفیت بافر میان هر دو ماشین است (اسکالر برای همه، پیش‌فرض "
        "صفر یعنی تحویل مستقیم). ماشینی که کارش تمام شود و بافر "
        "پایین‌دست پر و ماشین بعدی مشغول باشد کار را نگه می‌دارد و "
        "مسدود می‌ماند. done زمان پایان هر کار و info دامنهٔ زمانی، "
        "گذردهی، بهره‌وری، زمان و سهم انسداد هر ماشین، بیشینهٔ اشغال "
        "بافرها و میانگین زمان جریان و کار در جریان را می‌دهد.\n"
        "مثال: [done, info] = productionsim(3, [2 5], 0)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
