"""Phase 896: publish-subscribe broker (pubsubbroker).

Subscriptions are 'subscriber:pattern' strings and messages are
'topic:value'; a pattern is an exact topic, '*' for everything,
or 'prefix.*' for a topic family (matching 'prefix.child' but
not 'prefix' itself).  Each message is delivered once per
matching subscriber -- duplicate matches through several patterns
are counted and dropped, as a real broker deduplicates -- and
the delivery log is ordered by message, then subscriber.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def strings_of(value, name):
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
                        f"pubsubbroker: هر {name} رشته است")
                out.append(text.strip())
            return out
        text = H["text_of"](value)
        if text is not None:
            return [text.strip()]
        raise EvalError(
            f"pubsubbroker: {name} آرایهٔ سلولی رشته‌هاست")

    def matches(pattern, topic):
        if pattern == "*":
            return True
        if pattern.endswith(".*"):
            return topic.startswith(pattern[:-1])
        return pattern == topic

    def pubsubbroker(it, a):
        if len(a) != 2:
            raise EvalError(
                "pubsubbroker دو ورودی می‌خواهد: "
                "[log, info] = pubsubbroker(subscriptions, "
                "messages)")
        sub_texts = strings_of(a[0], "اشتراک")
        msg_texts = strings_of(a[1], "پیام")
        if not sub_texts or not msg_texts:
            raise EvalError(
                "pubsubbroker: دست‌کم یک اشتراک و یک پیام لازم "
                "است")
        if len(sub_texts) > 10000 or len(msg_texts) > 10000:
            raise EvalError(
                "pubsubbroker: ورودی‌ها بیش از اندازه‌اند")
        subscriptions = []
        for text in sub_texts:
            head, sep, pattern = text.partition(":")
            if not sep or not pattern:
                raise EvalError(
                    "pubsubbroker: اشتراک "
                    "'subscriber:pattern' است")
            try:
                subscriber = int(head)
            except ValueError:
                raise EvalError(
                    "pubsubbroker: شمارهٔ مشترک عدد صحیح "
                    "است") from None
            if subscriber < 1:
                raise EvalError(
                    "pubsubbroker: شمارهٔ مشترک مثبت است")
            subscriptions.append((subscriber, pattern))
        messages = []
        for text in msg_texts:
            topic, sep, tail = text.rpartition(":")
            if not sep or not topic:
                raise EvalError(
                    "pubsubbroker: پیام 'topic:value' است")
            try:
                value = float(tail)
            except ValueError:
                raise EvalError(
                    "pubsubbroker: مقدار پیام عدد است") from None
            messages.append((topic, value))
        log = []
        duplicates_ignored = 0
        undelivered = []
        counts = {}
        for msg_idx, (topic, value) in enumerate(messages):
            matched = [sub for sub, pattern in subscriptions
                       if matches(pattern, topic)]
            unique = sorted(set(matched))
            duplicates_ignored += len(matched) - len(unique)
            if not unique:
                undelivered.append(msg_idx + 1)
            for subscriber in unique:
                log.append([msg_idx + 1, subscriber, value])
                counts[subscriber] = counts.get(subscriber, 0) + 1
        subscribers = sorted({sub for sub, _ in subscriptions})
        fields = ["deliveries", "subscribers", "perSubscriber",
                  "undelivered", "duplicatesIgnored", "nMessages",
                  "nSubscriptions"]
        row = {
            "deliveries": num(len(log)),
            "subscribers": np.array([subscribers], dtype=float),
            "perSubscriber": np.array(
                [[counts.get(s, 0) for s in subscribers]],
                dtype=float),
            "undelivered": np.array([undelivered], dtype=float)
            if undelivered else np.zeros((1, 0)),
            "duplicatesIgnored": num(duplicates_ignored),
            "nMessages": num(len(messages)),
            "nSubscriptions": num(len(subscriptions)),
        }
        info = StructArray(fields, [[row]])
        log_arr = np.array(log, dtype=float) if log \
            else np.zeros((0, 3))
        return multi_out(it, [log_arr, info])

    return {
        "pubsubbroker": (
            pubsubbroker,
            "[log, info] = pubsubbroker(subscriptions, messages)\n"
            "کارگزار انتشار-اشتراک: اشتراک‌ها رشته‌های "
            "'subscriber:pattern' و پیام‌ها 'topic:value' هستند؛ "
            "الگو یا موضوع دقیق است یا '*' برای همه یا 'prefix.*' "
            "برای خانوادهٔ موضوع (با 'prefix.child' می‌خواند، با "
            "خود 'prefix' نه). هر پیام به هر مشترک منطبق یک بار "
            "می‌رسد و انطباق‌های تکراری از چند الگو شمرده و حذف "
            "می‌شوند؛ log سطرهای [پیام مشترک مقدار] به ترتیب پیام "
            "و مشترک است و info پیام‌های بی‌گیرنده را نیز دارد.\n"
            "مثال: [log, info] = pubsubbroker({'1:sports.*', "
            "'2:news'}, {'sports.football:10', 'news:5'})",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
