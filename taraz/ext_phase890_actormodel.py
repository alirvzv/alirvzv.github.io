"""Phase 890: actor model (actormodel).

Counter actors with private state and FIFO mailboxes, scheduled
round-robin: in each round every actor processes at most one
message, in actor order.  A message 'to:value:hops' adds value to
the receiving actor's state; while hops remain, the actor
forwards the same value to the next actor (wrapping around) with
hops decremented, appended to that mailbox -- so a forwarded
message may still be processed in the same round if its actor's
turn has not come yet.  No shared state is ever touched: states
change only inside the owning actor.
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

    def messages_of(value):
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
                        "actormodel: هر پیام رشته است")
                out.append(text.strip().lower())
            return out
        text = H["text_of"](value)
        if text is not None:
            return [text.strip().lower()]
        raise EvalError(
            "actormodel: پیام‌ها آرایهٔ سلولی رشته‌ها هستند: "
            "{'1:10:2'}")

    def actormodel(it, a):
        if len(a) != 2:
            raise EvalError(
                "actormodel دو ورودی می‌خواهد: "
                "[states, info] = actormodel(nActors, messages)")
        try:
            nv = float(H["scalar"](a[0]))
        except EvalError:
            raise EvalError(
                "actormodel: nActors عدد صحیح است") from None
        if nv != int(nv) or not 1 <= nv <= 1000:
            raise EvalError(
                "actormodel: nActors میان 1 و 1000 است")
        n_actors = int(nv)
        messages = messages_of(a[1])
        if not messages:
            raise EvalError("actormodel: دست‌کم یک پیام لازم است")
        if len(messages) > 1000:
            raise EvalError("actormodel: پیام‌ها بیش از اندازه‌اند")
        mailboxes = [deque() for _ in range(n_actors)]
        total_work = 0
        for idx, message in enumerate(messages):
            parts = message.split(":")
            if len(parts) != 3:
                raise EvalError(
                    "actormodel: پیام 'to:value:hops' است")
            try:
                to = int(parts[0])
                value = float(parts[1])
                hops = int(parts[2])
            except ValueError:
                raise EvalError(
                    "actormodel: پیام 'to:value:hops' عددی "
                    "است") from None
            if not 1 <= to <= n_actors:
                raise EvalError(
                    "actormodel: گیرندهٔ پیام در بازهٔ کنشگران "
                    "است")
            if hops < 0 or hops > 1000:
                raise EvalError(
                    "actormodel: hops میان 0 و 1000 است")
            total_work += hops + 1
            mailboxes[to - 1].append((idx + 1, value, hops))
        if total_work > 100000:
            raise EvalError(
                "actormodel: زنجیرهٔ ارسال‌ها بیش از اندازه است")
        states = [0.0] * n_actors
        per_actor = [0] * n_actors
        processed_order = []
        forwarded = 0
        next_id = len(messages) + 1
        max_mailbox = max(len(box) for box in mailboxes)
        rounds = 0
        while any(mailboxes):
            rounds += 1
            for actor in range(n_actors):
                if not mailboxes[actor]:
                    continue
                msg_id, value, hops = mailboxes[actor].popleft()
                states[actor] += value
                per_actor[actor] += 1
                processed_order.append(msg_id)
                if hops > 0:
                    target = (actor + 1) % n_actors
                    mailboxes[target].append(
                        (next_id, value, hops - 1))
                    next_id += 1
                    forwarded += 1
                    max_mailbox = max(max_mailbox,
                                      len(mailboxes[target]))
        fields = ["processedOrder", "processedCount", "rounds",
                  "perActorProcessed", "maxMailbox",
                  "initialMessages", "forwardedCount", "nActors"]
        row = {
            "processedOrder": np.array([processed_order],
                                       dtype=float),
            "processedCount": num(len(processed_order)),
            "rounds": num(rounds),
            "perActorProcessed": np.array([per_actor],
                                          dtype=float),
            "maxMailbox": num(max_mailbox),
            "initialMessages": num(len(messages)),
            "forwardedCount": num(forwarded),
            "nActors": num(n_actors),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [np.array([states], dtype=float), info])

    return {
        "actormodel": (
            actormodel,
            "[states, info] = actormodel(nActors, messages)\n"
            "مدل کنشگر: کنشگران شمارنده با حالت خصوصی و صندوق "
            "پیام FIFO، با زمان‌بندی نوبتی؛ در هر دور هر کنشگر "
            "حداکثر یک پیام را به ترتیب شماره پردازش می‌کند. پیام "
            "'to:value:hops' مقدار value را به حالت گیرنده "
            "می‌افزاید و تا hops مانده باشد، همان مقدار را به "
            "کنشگر بعدی (با پیچش) می‌فرستد؛ پیام فرستاده‌شده اگر "
            "نوبت گیرنده‌اش هنوز نرسیده باشد در همان دور پردازش "
            "می‌شود. states حالت پایانی و info ترتیب پردازش، "
            "دورها و شمار پیام هر کنشگر را دارد.\n"
            "مثال: [states, info] = actormodel(3, {'1:10:2'})",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
