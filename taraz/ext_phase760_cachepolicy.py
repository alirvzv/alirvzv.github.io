"""Phase 760: cache replacement policies (cachepolicy).

Simulates LRU, FIFO, LFU (ties broken by recency), CLOCK
(second-chance) and Belady OPT (evict the page used farthest in
the future; the offline lower bound on misses) over a request
trace, or all five at once with policy 'all' for comparison.
Reports hits, misses, hit rate, eviction count and order, and
the final cache contents in policy order.
"""
from collections import OrderedDict


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def rowvec(xs):
        return np.array([list(xs)], dtype=float) if xs else \
            np.empty((1, 0))

    POLICIES = ("lru", "fifo", "lfu", "clock", "opt")

    def simulate(trace, cap, policy):
        hits = 0
        evictions = []
        if policy in ("lru", "fifo"):
            cache = OrderedDict()
            for page in trace:
                if page in cache:
                    hits += 1
                    if policy == "lru":
                        cache.move_to_end(page)
                else:
                    if len(cache) >= cap:
                        evicted, _ = cache.popitem(last=False)
                        evictions.append(evicted)
                    cache[page] = True
            final = list(cache.keys())
        elif policy == "lfu":
            freq = {}
            last = {}
            cache = set()
            for i, page in enumerate(trace):
                if page in cache:
                    hits += 1
                    freq[page] += 1
                    last[page] = i
                else:
                    if len(cache) >= cap:
                        victim = min(cache,
                                     key=lambda p: (freq[p], last[p]))
                        cache.discard(victim)
                        evictions.append(victim)
                    cache.add(page)
                    freq[page] = freq.get(page, 0) + 1
                    last[page] = i
            final = sorted(cache, key=lambda p: last[p])
        elif policy == "clock":
            slots = [None] * cap
            ref = [0] * cap
            hand = 0
            filled = 0
            for page in trace:
                if page in slots:
                    hits += 1
                    ref[slots.index(page)] = 1
                else:
                    if filled < cap:
                        slots[filled] = page
                        ref[filled] = 1
                        filled += 1
                        hand = filled % cap
                    else:
                        while ref[hand]:
                            ref[hand] = 0
                            hand = (hand + 1) % cap
                        evictions.append(slots[hand])
                        slots[hand] = page
                        ref[hand] = 1
                        hand = (hand + 1) % cap
            final = [s for s in slots if s is not None]
        else:  # opt
            cache = []
            for i, page in enumerate(trace):
                if page in cache:
                    hits += 1
                else:
                    if len(cache) >= cap:
                        def next_use(p):
                            for j in range(i + 1, len(trace)):
                                if trace[j] == p:
                                    return j
                            return len(trace) + 1
                        victim = max(cache, key=next_use)
                        cache.remove(victim)
                        evictions.append(victim)
                    cache.append(page)
            final = list(cache)
        return hits, evictions, final

    def cachepolicy(it, a):
        if len(a) not in (2, 3):
            raise EvalError("cachepolicy ردّ درخواست، گنجایش و سیاست "
                            "می‌خواهد: out = cachepolicy([1 2 3 1 "
                            "4 1], 3, 'lru')")
        try:
            arr = np.asarray(H["as_array"](a[0]), dtype=float)
        except Exception:
            raise EvalError("cachepolicy: ردّ درخواست بردار عددی "
                            "است") from None
        trace = [float(x) for x in arr.ravel(order="F")]
        if not trace:
            raise EvalError("cachepolicy: ردّ درخواست تهی است")
        if len(trace) > 100000:
            raise EvalError("cachepolicy: بیش از 100000 درخواست "
                            "پذیرفته نمی‌شود")
        if any(x != int(x) for x in trace):
            raise EvalError("cachepolicy: شناسهٔ صفحه‌ها عدد صحیح‌اند")
        trace = [int(x) for x in trace]
        try:
            cv = float(H["scalar"](a[1]))
        except EvalError:
            raise EvalError("cachepolicy: گنجایش عدد صحیح مثبت است") \
                from None
        if cv != int(cv) or not 1 <= cv <= 100000:
            raise EvalError("cachepolicy: گنجایش میان 1 و 100000 "
                            "است")
        cap = int(cv)
        policy = "lru"
        if len(a) == 3:
            t = H["text_of"](a[2])
            if t is None or t.strip().lower() not in POLICIES + \
                    ("all",):
                raise EvalError("cachepolicy: سیاست یکی از 'lru' و "
                                "'fifo' و 'lfu' و 'clock' و 'opt' "
                                "و 'all' است")
            policy = t.strip().lower()

        if policy == "all":
            names, hit_rates, misses = [], [], []
            for pol in POLICIES:
                hits, _, _ = simulate(trace, cap, pol)
                names.append(pol)
                hit_rates.append(hits / len(trace))
                misses.append(len(trace) - hits)
            fields = ["policies", "hitRates", "misses", "capacity",
                      "requests", "bestPolicy", "policy"]
            row = {
                "policies": CellArray([[p for p in names]]),
                "hitRates": rowvec(hit_rates),
                "misses": rowvec(misses),
                "capacity": num(cap),
                "requests": num(len(trace)),
                "bestPolicy": names[int(np.argmax(hit_rates))],
                "policy": "all",
            }
            return StructArray(fields, [[row]])

        hits, evictions, final = simulate(trace, cap, policy)
        fields = ["hits", "misses", "hitRate", "evictions",
                  "evictionCount", "finalCache", "capacity",
                  "requests", "policy", "distinctPages"]
        row = {
            "hits": num(hits),
            "misses": num(len(trace) - hits),
            "hitRate": num(hits / len(trace)),
            "evictions": rowvec(evictions),
            "evictionCount": num(len(evictions)),
            "finalCache": rowvec(final),
            "capacity": num(cap),
            "requests": num(len(trace)),
            "policy": policy,
            "distinctPages": num(len(set(trace))),
        }
        return StructArray(fields, [[row]])

    return {"cachepolicy": (
        cachepolicy,
        "out = cachepolicy(trace, capacity, policy)\n"
        "سیاست‌های جایگزینی کش روی ردّ درخواست شبیه‌سازی می‌شوند: "
        "LRU و FIFO و LFU (شکست تساوی با تازگی) و CLOCK "
        "(فرصت دوم) و OPT بلدی که صفحهٔ دوردست‌ترین کاربرد آینده را "
        "بیرون می‌اندازد و کران پایین آفلاین خطاهاست؛ سیاست 'all' "
        "هر پنج را برای مقایسه کنار هم می‌نشاند. خروجی برخورد و خطا "
        "و نرخ برخورد، ترتیب بیرون‌انداختن‌ها و محتوای پایانی کش "
        "را دارد.\n"
        "مثال: out = cachepolicy([1 2 3 4 1 2 5 1 2 3 4 5], 3, "
        "'all');",
        (-1, 1), "دادهٔ بزرگ و سامانه")}
