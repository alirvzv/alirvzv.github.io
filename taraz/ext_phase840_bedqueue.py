"""Phase 840: bedqueue -- hospital bed capacity (Erlang C).

Offered load a = arrivalRate * meanLOS (Erlangs).  Finds the
smallest bed count c > a whose Erlang-C probability that an
arriving patient must wait is at most the target; mean wait
Wq = Pw * meanLOS / (c - a).  Erlang B blocking at that c is
reported too (the loss view: turned-away probability).
Erlang B is computed by its stable recursion.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    import math

    def num(x):
        return np.array([[float(x)]])

    def sc(v, name):
        try:
            x = float(H["scalar"](v))
        except Exception:
            raise EvalError(f"bedqueue: {name} اسکالر عددی است") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"bedqueue: {name} متناهی است")
        return x

    def erlang_b(a, c):
        b = 1.0
        for k in range(1, c + 1):
            b = a * b / (k + a * b)
        return b

    def erlang_c(a, c):
        b = erlang_b(a, c)
        return c * b / (c - a * (1 - b))

    def bedqueue(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError("bedqueue دو یا سه ورودی می‌خواهد: "
                            "[beds, info] = bedqueue(arrivalRate, "
                            "meanLOS, targetWaitProb)")
        lam = sc(a[0], "arrivalRate")
        los = sc(a[1], "meanLOS")
        target = sc(a[2], "targetWaitProb") if len(a) == 3 \
            else 0.1
        if lam <= 0 or los <= 0:
            raise EvalError("bedqueue: arrivalRate نرخ ورود و "
                            "meanLOS میانگین مدت بستری، هر دو "
                            "مثبت و هم‌واحد زمانی‌اند")
        if not 0 < target < 1:
            raise EvalError("bedqueue: targetWaitProb احتمال "
                            "هدف انتظار میان 0 و 1 است")
        offered = lam * los
        if offered > 100000:
            raise EvalError("bedqueue: بار عرضه‌شده از سقف "
                            "100000 ارلنگ گذشت")
        beds = int(math.floor(offered)) + 1
        cap = beds + 100000
        while erlang_c(offered, beds) > target:
            beds += 1
            if beds > cap:
                raise EvalError("bedqueue: با این هدف به تخت "
                                "بیش از سقف جست‌وجو نیاز است")
        prob_wait = erlang_c(offered, beds)
        blocking = erlang_b(offered, beds)
        beds85 = int(math.ceil(offered / 0.85))
        fields = ["offeredLoad", "occupancy", "probWait",
                  "meanWait", "probBlocking", "bedsFor85",
                  "targetWaitProb"]
        row = {
            "offeredLoad": num(offered),
            "occupancy": num(offered / beds),
            "probWait": num(prob_wait),
            "meanWait": num(prob_wait * los / (beds - offered)),
            "probBlocking": num(blocking),
            "bedsFor85": num(beds85),
            "targetWaitProb": num(target),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(beds), info])

    return {
        "bedqueue": (
            bedqueue,
            "[beds, info] = bedqueue(arrivalRate, meanLOS, "
            "targetWaitProb)\n"
            "ظرفیت تخت بیمارستان با مدل ارلنگ C: بار عرضه‌شده "
            "arrivalRate*meanLOS ارلنگ است و beds کمترین شمار "
            "تخت است که احتمال انتظار بیمار تازه‌وارد از هدف "
            "(پیش‌فرض 0.1) بیشتر نشود. info اشغال میانگین، "
            "احتمال انتظار، میانگین زمان انتظار در همان واحد "
            "زمانی meanLOS، احتمال ردشدن در مدل تلفاتی ارلنگ B "
            "و شمار تخت برای اشغال ۸۵ درصد را می‌دهد.\n"
            "مثال: [beds, info] = bedqueue(8, 5, 0.1)",
            (-1, 2), "سلامت و اپیدمیولوژی"),
    }
