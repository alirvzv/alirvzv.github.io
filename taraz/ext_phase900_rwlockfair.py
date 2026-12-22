"""Phase 900: fair read-write lock (rwlockfair).

A fair (FIFO) read-write lock over a request trace of
[arrival, isWrite, duration] rows: readers share, a writer is
exclusive, and grants come strictly from the head of the queue,
so a reader arriving while a writer waits queues behind it
instead of barging in -- writer starvation is impossible, at the
price of reader latency.  Consecutive readers at the head are
granted as one batch.  The simulation is event-driven over
arrivals and completions, so every grant time is exact.
"""
from collections import deque


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def rwlockfair(it, a):
        if len(a) != 1:
            raise EvalError(
                "rwlockfair یک ورودی می‌خواهد: "
                "[starts, info] = rwlockfair(requests)")
        if H["text_of"](a[0]) is not None:
            raise EvalError(
                "rwlockfair: requests ماتریس عددی است")
        arr = H["as_array"](a[0])
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(
                    "rwlockfair: requests مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] == 0:
            raise EvalError(
                "rwlockfair: requests ماتریس n×3 است: "
                "[arrival isWrite duration]")
        if not np.all(np.isfinite(arr)):
            raise EvalError("rwlockfair: requests متناهی است")
        if arr.shape[0] > 10000:
            raise EvalError(
                "rwlockfair: درخواست‌ها بیش از اندازه‌اند")
        arrivals = arr[:, 0]
        is_write = arr[:, 1]
        durations = arr[:, 2]
        if np.any(arrivals < 0) or np.any(np.diff(arrivals) < 0):
            raise EvalError(
                "rwlockfair: arrival نامنفی و ناکاهشی است")
        if np.any((is_write != 0) & (is_write != 1)):
            raise EvalError(
                "rwlockfair: isWrite یا 0 (خواندن) است یا 1 "
                "(نوشتن)")
        if np.any(durations <= 0):
            raise EvalError("rwlockfair: duration مثبت است")
        n = arr.shape[0]
        start = np.zeros(n)
        finish = np.zeros(n)
        grant_order = []
        queue = deque()
        running = []  # (finish, index)
        active_readers = 0
        writer_active = False
        max_readers = 0
        next_arrival = 0
        granted = 0
        time = float(arrivals[0])
        while granted < n or running:
            # Completions first, then arrivals at this instant.
            still_running = []
            for done_at, idx in running:
                if done_at <= time:
                    if is_write[idx]:
                        writer_active = False
                    else:
                        active_readers -= 1
                else:
                    still_running.append((done_at, idx))
            running = still_running
            while next_arrival < n \
                    and arrivals[next_arrival] <= time:
                queue.append(next_arrival)
                next_arrival += 1
            # Grant strictly from the queue head.
            while queue:
                idx = queue[0]
                if is_write[idx]:
                    if writer_active or active_readers:
                        break
                    queue.popleft()
                    writer_active = True
                else:
                    if writer_active:
                        break
                    queue.popleft()
                    active_readers += 1
                    max_readers = max(max_readers, active_readers)
                start[idx] = time
                finish[idx] = time + durations[idx]
                running.append((finish[idx], idx))
                grant_order.append(idx + 1)
                granted += 1
            if granted >= n and not running:
                break
            future = [done_at for done_at, _ in running]
            if next_arrival < n:
                future.append(float(arrivals[next_arrival]))
            if not future:  # pragma: no cover - cannot happen
                break
            time = min(future)
        wait = start - arrivals
        makespan = float(finish.max())
        span = makespan - float(arrivals.min())
        writer_wait = wait[is_write == 1]
        reader_wait = wait[is_write == 0]
        fields = ["finish", "wait", "grantOrder",
                  "maxConcurrentReaders", "makespan", "span",
                  "meanReaderWait", "meanWriterWait",
                  "maxWriterWait", "throughput", "nReaders",
                  "nWriters"]
        row = {
            "finish": np.array([finish]),
            "wait": np.array([wait]),
            "grantOrder": np.array([grant_order], dtype=float),
            "maxConcurrentReaders": num(max_readers),
            "makespan": num(makespan),
            "span": num(span),
            "meanReaderWait": num(float(reader_wait.mean()))
            if reader_wait.size else num(0),
            "meanWriterWait": num(float(writer_wait.mean()))
            if writer_wait.size else num(0),
            "maxWriterWait": num(float(writer_wait.max()))
            if writer_wait.size else num(0),
            "throughput": num(n / span) if span > 0 else num(0),
            "nReaders": num(int((is_write == 0).sum())),
            "nWriters": num(int((is_write == 1).sum())),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [np.array([start]), info])

    return {
        "rwlockfair": (
            rwlockfair,
            "[starts, info] = rwlockfair(requests)\n"
            "قفل خواندن-نوشتن عادلانه (FIFO) بر رد درخواست‌های "
            "[arrival isWrite duration]: خوانندگان هم‌زمان "
            "می‌خوانند، نویسنده انحصاری است و اعطا سخت‌گیرانه از "
            "سر صف است، پس خواننده‌ای که هنگام انتظار نویسنده "
            "می‌رسد پشت او می‌نشیند و جلو نمی‌زند؛ گرسنگی "
            "نویسنده ناممکن است و بهای آن تأخیر خواننده است. "
            "خوانندگان پیاپی سر صف یک‌جا اعطا می‌شوند؛ starts "
            "زمان اعطای هر درخواست و info پایان، انتظار، ترتیب "
            "اعطا و بیشینهٔ خوانندگان هم‌زمان را دارد.\n"
            "مثال: [starts, info] = rwlockfair([0 0 5; 1 1 2; "
            "2 0 1])",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
