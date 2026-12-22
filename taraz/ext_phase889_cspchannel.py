"""Phase 889: CSP channels (cspchannel).

A Go-style channel with a fixed buffer capacity, driven by an
event script of 'send:value' and 'recv' attempts.  A send that
finds the buffer full (or, at capacity zero, no waiting receiver)
blocks and queues FIFO; a recv on an empty channel blocks the
same way.  Blocked partners are woken in FIFO order as later
events arrive, exactly as a CSP runtime schedules them; whatever
is still blocked at the end of the script is reported, deadlock
included.
"""
from collections import deque


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def events_of(value):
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
                        "cspchannel: هر رویداد رشته است")
                out.append(text.strip().lower())
            return out
        text = H["text_of"](value)
        if text is not None:
            return [text.strip().lower()]
        raise EvalError(
            "cspchannel: رویدادها آرایهٔ سلولی رشته‌ها هستند: "
            "{'send:1', 'recv'}")

    def cspchannel(it, a):
        if len(a) != 2:
            raise EvalError(
                "cspchannel دو ورودی می‌خواهد: "
                "[received, info] = cspchannel(capacity, events)")
        try:
            cv = float(H["scalar"](a[0]))
        except EvalError:
            raise EvalError(
                "cspchannel: capacity عدد صحیح است") from None
        if cv != int(cv) or not 0 <= cv <= 10000:
            raise EvalError(
                "cspchannel: capacity میان 0 و 10000 است")
        capacity = int(cv)
        events = events_of(a[1])
        if not events:
            raise EvalError("cspchannel: دست‌کم یک رویداد لازم است")
        if len(events) > 100000:
            raise EvalError("cspchannel: رویدادها بیش از اندازه‌اند")
        buffer = deque()
        pending_sends = deque()
        pending_recvs = 0
        received = []
        completed_sends = 0
        max_occupancy = 0
        for event in events:
            if event == "recv":
                if buffer:
                    received.append(buffer.popleft())
                    if pending_sends:
                        buffer.append(pending_sends.popleft())
                        completed_sends += 1
                elif pending_sends:
                    received.append(pending_sends.popleft())
                    completed_sends += 1
                else:
                    pending_recvs += 1
            elif event.startswith("send:"):
                try:
                    value = float(event[5:])
                except ValueError:
                    raise EvalError(
                        "cspchannel: مقدار send عدد است: "
                        "'send:5'") from None
                if pending_recvs:
                    pending_recvs -= 1
                    received.append(value)
                    completed_sends += 1
                elif len(buffer) < capacity:
                    buffer.append(value)
                    completed_sends += 1
                    max_occupancy = max(max_occupancy, len(buffer))
                else:
                    pending_sends.append(value)
            else:
                raise EvalError(
                    "cspchannel: رویداد یا 'send:value' است یا "
                    "'recv'")
        blocked_senders = len(pending_sends)
        fields = ["capacity", "completedSends", "completedRecvs",
                  "blockedSenders", "blockedReceivers", "buffered",
                  "bufferedCount", "pendingSendValues",
                  "maxOccupancy", "deadlock"]
        row = {
            "capacity": num(capacity),
            "completedSends": num(completed_sends),
            "completedRecvs": num(len(received)),
            "blockedSenders": num(blocked_senders),
            "blockedReceivers": num(pending_recvs),
            "buffered": np.array([list(buffer)], dtype=float)
            if buffer else np.zeros((1, 0)),
            "bufferedCount": num(len(buffer)),
            "pendingSendValues":
                np.array([list(pending_sends)], dtype=float)
                if pending_sends else np.zeros((1, 0)),
            "maxOccupancy": num(max_occupancy),
            "deadlock": num(1 if blocked_senders + pending_recvs
                            else 0),
        }
        info = StructArray(fields, [[row]])
        received_arr = np.array([received], dtype=float) \
            if received else np.zeros((1, 0))
        return multi_out(it, [received_arr, info])

    return {
        "cspchannel": (
            cspchannel,
            "[received, info] = cspchannel(capacity, events)\n"
            "کانال CSP به سبک Go با بافر capacity و اسکریپت "
            "رویدادهای 'send:value' و 'recv': ارسال روی بافر پر "
            "(یا در capacity صفر، بی‌گیرندهٔ منتظر) مسدود و در صف "
            "FIFO می‌نشیند و دریافت از کانال خالی نیز چنین است؛ "
            "شریک‌های مسدود با رویدادهای بعدی به ترتیب FIFO بیدار "
            "می‌شوند. received مقادیر دریافتی به ترتیب است و info "
            "ارسال‌ها و دریافت‌های کامل، مسدودهای پایانی، محتوای "
            "بافر و بن‌بست را دارد.\n"
            "مثال: [received, info] = cspchannel(1, "
            "{'send:1', 'send:2', 'recv', 'recv'})",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
