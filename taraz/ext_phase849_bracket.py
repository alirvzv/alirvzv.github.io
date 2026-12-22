"""Phase 849: bracket -- single-elimination seeding and simulation.

Standard recursive seeding: seedOrder(2m) interleaves s and
2m+1-s over seedOrder(m), so the top seeds are kept apart as
long as possible and every first-round pair sums to size+1.
With a non-power-of-two field the top seeds receive byes
(opponent 0).  Given a ratings vector and 'simulate', the whole
bracket is Monte-Carlo simulated with Elo win probabilities
1/(1+10^(-(Ri-Rj)/400)) under a fixed seed, giving championship
and finalist probabilities per seed; equal ratings reproduce
the uniform 1/n championship probability.
"""
import math


def _seed_order(size):
    order = [1, 2]
    while len(order) < size:
        m = len(order)
        nxt = []
        for s in order:
            nxt.append(s)
            nxt.append(2 * m + 1 - s)
        order = nxt
    return order


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def bracket(it, a):
        if not 1 <= len(a) <= 4:
            raise EvalError(
                "bracket یک تا چهار ورودی می‌خواهد: "
                "[pairs, info] = bracket(n) یا "
                "[pairs, info] = bracket(ratings, 'simulate', "
                "trials, seed)")
        try:
            arr = np.asarray(H["as_array"](a[0]), dtype=float)
        except Exception:
            raise EvalError("bracket: ورودی نخست شمار تیم‌ها یا "
                            "بردار رتبه‌هاست") from None
        simulate = False
        trials, seed = 10000, 1
        rest = list(a[1:])
        if rest and H["text_of"](rest[0]) is not None:
            if H["text_of"](rest[0]).strip().lower() != "simulate":
                raise EvalError("bracket: تنها گزینهٔ متنی "
                                "'simulate' است")
            simulate = True
            rest = rest[1:]
        if rest:
            if not simulate:
                raise EvalError("bracket: ورودی افزوده فقط با "
                                "'simulate' می‌آید")
            try:
                trials = float(H["scalar"](rest[0]))
            except Exception:
                raise EvalError("bracket: trials عدد صحیح است") \
                    from None
            if trials != int(trials) or not 100 <= trials <= 1000000:
                raise EvalError("bracket: trials میان ۱۰۰ و "
                                "۱۰۰۰۰۰۰ است")
            trials = int(trials)
        if len(rest) > 1:
            try:
                seed = float(H["scalar"](rest[1]))
            except Exception:
                raise EvalError("bracket: seed عدد صحیح است") \
                    from None
            if seed != int(seed) or not 0 <= seed <= 2 ** 31 - 1:
                raise EvalError("bracket: seed عدد صحیح نامنفی "
                                "است")
            seed = int(seed)
        if arr.size == 1 and not simulate:
            n = float(arr.ravel()[0])
            if n != int(n) or not 2 <= n <= 1024:
                raise EvalError("bracket: شمار تیم‌ها عدد صحیح "
                                "میان ۲ و ۱۰۲۴ است")
            n = int(n)
            ratings = None
        else:
            if min(arr.shape) != 1 or arr.size < 2 or arr.size > 1024:
                raise EvalError("bracket: بردار رتبه‌ها میان ۲ و "
                                "۱۰۲۴ عضو دارد")
            if not np.all(np.isfinite(arr)):
                raise EvalError("bracket: رتبه‌ها متناهی‌اند")
            ratings = [float(x) for x in arr.ravel()]
            n = len(ratings)
            if simulate is False and len(a) > 1:
                raise EvalError("bracket: با بردار رتبه فقط "
                                "'simulate' می‌آید")
        size = 1
        while size < n:
            size *= 2
        order = _seed_order(size) if size > 1 else [1]
        pairs = []
        for k in range(0, size, 2):
            x, y = order[k], order[k + 1]
            pairs.append([x if x <= n else 0, y if y <= n else 0])
        byes = sorted(p[0] for p in pairs if p[1] == 0 and p[0])
        rounds = int(math.log2(size))
        champ = np.zeros(n)
        finalist = np.zeros(n)
        if simulate:
            rng = np.random.default_rng(seed)
            # slots hold seed indices (0-based) or -1 for a bye
            slots = [(s - 1 if s <= n else -1) for s in order]
            for _ in range(trials):
                cur = list(slots)
                while len(cur) > 1:
                    if len(cur) == 2:
                        for s in cur:
                            if s >= 0:
                                finalist[s] += 1
                    nxt = []
                    for k in range(0, len(cur), 2):
                        x, y = cur[k], cur[k + 1]
                        if x < 0:
                            nxt.append(y)
                        elif y < 0:
                            nxt.append(x)
                        else:
                            p = 1.0 / (1.0 + 10.0 ** (
                                -(ratings[x] - ratings[y]) / 400.0))
                            nxt.append(x if rng.random() < p else y)
                    cur = nxt
                champ[cur[0]] += 1
            champ /= trials
            finalist /= trials
        fields = ["size", "rounds", "seedOrder", "byes", "nTeams",
                  "champProb", "finalistProb", "trials", "seed"]
        info = StructArray(fields, [[{
            "size": num(size),
            "rounds": num(rounds),
            "seedOrder": np.array([order], dtype=float),
            "byes": np.array([byes], dtype=float) if byes
            else np.empty((1, 0)),
            "nTeams": num(n),
            "champProb": np.array([champ], dtype=float),
            "finalistProb": np.array([finalist], dtype=float),
            "trials": num(trials if simulate else 0),
            "seed": num(seed),
        }]])
        return multi_out(it, [np.array(pairs, dtype=float), info])

    return {"bracket": (
        bracket,
        "[pairs, info] = bracket(n)  یا  [pairs, info] = "
        "bracket(ratings, 'simulate', trials, seed)\n"
        "جدول حذفی تک‌حذفی با بذرگذاری استاندارد بازگشتی: ترتیب "
        "بذرها چنان است که بذرهای برتر دیرتر به هم می‌رسند و "
        "مجموع هر زوج دور نخست size+1 است؛ اگر شمار تیم‌ها توان "
        "۲ نباشد بذرهای برتر استراحت (حریف صفر) می‌گیرند. pairs "
        "زوج‌های دور نخست با شمارهٔ بذر است. با بردار رتبه و "
        "'simulate' کل جدول با احتمال برد Elo و بذر ثابت "
        "مونت‌کارلو شبیه‌سازی می‌شود و info احتمال قهرمانی و "
        "فینالیست‌شدن هر بذر را می‌دهد؛ رتبه‌های برابر احتمال "
        "قهرمانی یکنواخت 1/n می‌دهند.\n"
        "مثال: [pairs, info] = bracket([1600 1500 1500 1400 "
        "1450 1550 1350 1500], 'simulate', 20000, 7)",
        (-1, 2), "ورزش و بازی")}
