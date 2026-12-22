"""Phase 891: lock-free bounded queue (lockfreequeue).

Vyukov's bounded MPMC ring buffer, executed operation by
operation: capacity is a power of two, every cell carries a
sequence number, and enqueue/dequeue claim a position with a
single atomic counter increment, then check the cell's sequence
to decide success, full or empty -- no lock is ever taken.  The
script of 'enq:value' and 'deq' operations makes the sequence
arithmetic fully visible: info ends with the exact cell
sequences, positions and failed-operation counts.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def ops_of(value):
        if isinstance(value, CellArray):
            items = [value.data[i][j]
                     for i in range(len(value.data))
                     for j in range(len(value.data[0]))] \
                if value.data else []
            out = []
            for item in items:
                text = H["text_of"](item)
                if text is None:
                    raise EvalError(
                        "lockfreequeue: هر عمل رشته است")
                out.append(text.strip().lower())
            return out
        text = H["text_of"](value)
        if text is not None:
            return [text.strip().lower()]
        raise EvalError(
            "lockfreequeue: عمل‌ها آرایهٔ سلولی رشته‌ها هستند: "
            "{'enq:1', 'deq'}")

    def lockfreequeue(it, a):
        if len(a) != 2:
            raise EvalError(
                "lockfreequeue دو ورودی می‌خواهد: "
                "[dequeued, info] = lockfreequeue(capacity, ops)")
        try:
            cv = float(H["scalar"](a[0]))
        except EvalError:
            raise EvalError(
                "lockfreequeue: capacity عدد صحیح است") from None
        if cv != int(cv) or not 2 <= cv <= 4096 \
                or int(cv) & (int(cv) - 1):
            raise EvalError(
                "lockfreequeue: capacity توان دوی میان 2 و 4096 "
                "است")
        capacity = int(cv)
        ops = ops_of(a[1])
        if not ops:
            raise EvalError(
                "lockfreequeue: دست‌کم یک عمل لازم است")
        if len(ops) > 100000:
            raise EvalError(
                "lockfreequeue: عمل‌ها بیش از اندازه‌اند")
        mask = capacity - 1
        sequences = list(range(capacity))
        cells = [0.0] * capacity
        enqueue_pos = 0
        dequeue_pos = 0
        dequeued = []
        enqueued = 0
        failed_enq = 0
        failed_deq = 0
        for op in ops:
            if op == "deq":
                cell = dequeue_pos & mask
                diff = sequences[cell] - (dequeue_pos + 1)
                if diff == 0:
                    dequeued.append(cells[cell])
                    sequences[cell] = dequeue_pos + capacity
                    dequeue_pos += 1
                elif diff < 0:
                    failed_deq += 1
                else:  # pragma: no cover - cannot happen serially
                    failed_deq += 1
            elif op.startswith("enq:"):
                try:
                    value = float(op[4:])
                except ValueError:
                    raise EvalError(
                        "lockfreequeue: مقدار enq عدد است: "
                        "'enq:5'") from None
                cell = enqueue_pos & mask
                diff = sequences[cell] - enqueue_pos
                if diff == 0:
                    cells[cell] = value
                    sequences[cell] = enqueue_pos + 1
                    enqueue_pos += 1
                    enqueued += 1
                elif diff < 0:
                    failed_enq += 1
                else:  # pragma: no cover - cannot happen serially
                    failed_enq += 1
            else:
                raise EvalError(
                    "lockfreequeue: عمل یا 'enq:value' است یا "
                    "'deq'")
        contents = [cells[pos & mask]
                    for pos in range(dequeue_pos, enqueue_pos)]
        fields = ["capacity", "enqueued", "dequeuedCount",
                  "failedEnq", "failedDeq", "finalContents",
                  "size", "enqueuePos", "dequeuePos",
                  "cellSequences"]
        row = {
            "capacity": num(capacity),
            "enqueued": num(enqueued),
            "dequeuedCount": num(len(dequeued)),
            "failedEnq": num(failed_enq),
            "failedDeq": num(failed_deq),
            "finalContents": np.array([contents], dtype=float)
            if contents else np.zeros((1, 0)),
            "size": num(len(contents)),
            "enqueuePos": num(enqueue_pos),
            "dequeuePos": num(dequeue_pos),
            "cellSequences": np.array([sequences], dtype=float),
        }
        info = StructArray(fields, [[row]])
        dequeued_arr = np.array([dequeued], dtype=float) \
            if dequeued else np.zeros((1, 0))
        return multi_out(it, [dequeued_arr, info])

    return {
        "lockfreequeue": (
            lockfreequeue,
            "[dequeued, info] = lockfreequeue(capacity, ops)\n"
            "صف بی‌قفل کران‌دار ویوکوف (حلقهٔ MPMC): capacity "
            "توان دو است، هر خانه شمارهٔ توالی دارد و enq و deq "
            "با یک افزایش اتمی موقعیت می‌گیرند و از شمارهٔ توالی "
            "خانه موفقیت، پر بودن یا خالی بودن را می‌خوانند؛ هیچ "
            "قفلی گرفته نمی‌شود. ops اسکریپت 'enq:value' و 'deq' "
            "است؛ dequeued مقادیر برداشته‌شده به ترتیب و info "
            "شمارش شکست‌ها، محتوای پایانی و شمارهٔ توالی دقیق "
            "خانه‌ها را دارد.\n"
            "مثال: [dequeued, info] = lockfreequeue(4, "
            "{'enq:1', 'enq:2', 'deq'})",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
