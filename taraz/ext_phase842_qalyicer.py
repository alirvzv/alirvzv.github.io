"""Phase 842: qalyicer -- cost-effectiveness frontier and ICERs.

Strategies sorted by cost; strictly dominated (costlier and no
better) removed, then extended dominance: a strategy whose ICER
to the next is lower than its own ICER from the previous is
removed iteratively, leaving increasing frontier ICERs.
Net monetary benefit at a willingness-to-pay threshold picks
the recommended strategy.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, name):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"qalyicer: {name} بردار عددی است") \
                from None
        if arr.size == 0 or min(arr.shape) != 1 \
                or not np.all(np.isfinite(arr)):
            raise EvalError(f"qalyicer: {name} بردار ناتهی متناهی "
                            "است")
        return arr.ravel()

    def qalyicer(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError("qalyicer دو یا سه ورودی می‌خواهد: "
                            "[frontier, info] = qalyicer(costs, "
                            "qalys, wtp)")
        costs = vec(a[0], "costs")
        qalys = vec(a[1], "qalys")
        wtp = 50000.0
        if len(a) == 3:
            try:
                wtp = float(H["scalar"](a[2]))
            except Exception:
                raise EvalError("qalyicer: wtp اسکالر است") \
                    from None
            if not math.isfinite(wtp) or wtp < 0:
                raise EvalError("qalyicer: wtp آستانهٔ تمایل به "
                                "پرداخت نامنفی است")
        if len(costs) != len(qalys):
            raise EvalError("qalyicer: costs و qalys هم‌طول‌اند "
                            "(یک عضو برای هر راهبرد)")
        if len(costs) < 2:
            raise EvalError("qalyicer: دست‌کم 2 راهبرد لازم است")
        n = len(costs)
        order = sorted(range(n),
                       key=lambda i: (costs[i], -qalys[i]))
        dominated = np.zeros(n)
        keep = []
        best_qaly = -math.inf
        for i in order:
            if qalys[i] <= best_qaly:
                dominated[i] = 1
            else:
                keep.append(i)
                best_qaly = qalys[i]
        extended = np.zeros(n)
        changed = True
        while changed and len(keep) > 2:
            changed = False
            icers = [(costs[keep[k]] - costs[keep[k - 1]])
                     / (qalys[keep[k]] - qalys[keep[k - 1]])
                     for k in range(1, len(keep))]
            for k in range(len(icers) - 1):
                if icers[k] >= icers[k + 1]:
                    extended[keep[k + 1]] = 1
                    del keep[k + 1]
                    changed = True
                    break
        icer_frontier = [float("nan")]
        for k in range(1, len(keep)):
            icer_frontier.append(
                (costs[keep[k]] - costs[keep[k - 1]])
                / (qalys[keep[k]] - qalys[keep[k - 1]]))
        nmb = wtp * qalys - costs
        fields = ["icerFrontier", "dominated",
                  "extendedDominated", "nmb", "bestStrategy",
                  "wtp"]
        row = {
            "icerFrontier": np.array([icer_frontier]),
            "dominated": np.array([dominated]),
            "extendedDominated": np.array([extended]),
            "nmb": np.array([nmb]),
            "bestStrategy": num(int(np.argmax(nmb)) + 1),
            "wtp": num(wtp),
        }
        info = StructArray(fields, [[row]])
        frontier = np.array([[i + 1 for i in keep]], dtype=float)
        return multi_out(it, [frontier, info])

    return {
        "qalyicer": (
            qalyicer,
            "[frontier, info] = qalyicer(costs, qalys, wtp)\n"
            "مرز هزینه-اثربخشی راهبردها با هزینه و QALY هر یک: "
            "راهبردهای مغلوب (گران‌تر و نه بهتر) و مغلوب تعمیم‌یافته "
            "(ICER نزولی) حذف می‌شوند و frontier شمارهٔ یک‌مبنای "
            "راهبردهای مرز را به ترتیب هزینه می‌دهد. info نسبت "
            "هزینه-اثربخشی افزایشی هر گام مرز (هزینهٔ هر QALY "
            "افزوده)، پرچم‌های مغلوبیت، منفعت پولی خالص در آستانهٔ "
            "تمایل به پرداخت wtp (پیش‌فرض 50000) و بهترین راهبرد "
            "در آن آستانه را می‌دهد.\n"
            "مثال: [frontier, info] = qalyicer([0 1000 3000 2000 "
            "5000], [0 0.1 0.25 0.15 0.2], 20000)",
            (-1, 2), "سلامت و اپیدمیولوژی"),
    }
