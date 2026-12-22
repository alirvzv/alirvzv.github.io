"""Phase 453: (s, S) inventory policy simulation with full costing.

Each period: replenishment arrives, demand is met from stock (the
shortfall backlogs), then inventory position (on-hand - backlog +
outstanding) is reviewed; at or below s an order up to S is placed
and arrives after the lead time (lead 0 replenishes immediately,
after that period's demand).  Costs are holding per unit-period on
end-of-period stock, fixed per order, per unit ordered, and backlog
per unit-period.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"inventorysim: {what} باید عددی باشد") \
                from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"inventorysim: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel()

    def sc(v, what):
        a = vec(v, what)
        if a.size != 1:
            raise EvalError(f"inventorysim: {what} اسکالر است")
        return float(a[0])

    def inventorysim(it, a):
        if not 3 <= len(a) <= 6:
            raise EvalError("inventorysim سه تا شش ورودی می‌خواهد: "
                            "[orders, info] = inventorysim(demand, s, "
                            "S, lead, initial, costs)")
        demand = vec(a[0], "demand")
        s = sc(a[1], "s")
        S = sc(a[2], "S")
        lead = sc(a[3], "lead") if len(a) >= 4 else 1.0
        initial = sc(a[4], "initial") if len(a) >= 5 else S
        costs = np.array([1.0, 0.0, 0.0, 0.0])
        if len(a) == 6:
            costs = vec(a[5], "costs")
            if len(costs) != 4 or np.any(costs < 0):
                raise EvalError("inventorysim: costs بردار [نگهداری، "
                                "ثابت سفارش، واحد، کمبود] نامنفی است")
        if np.any(demand < 0):
            raise EvalError("inventorysim: تقاضا منفی نمی‌شود")
        if s < 0 or S <= s:
            raise EvalError("inventorysim: باید 0 <= s < S باشد")
        if lead < 0 or lead != int(lead):
            raise EvalError("inventorysim: lead عدد صحیح نامنفی است")
        lead = int(lead)
        if initial < 0:
            raise EvalError("inventorysim: موجودی آغازین منفی نمی‌شود")

        periods = len(demand)
        on_hand = float(initial)
        backlog = 0.0
        outstanding = 0.0
        pipeline = {}
        orders = np.zeros(periods)
        inv_sum = 0.0
        back_sum = 0.0
        filled_now = 0.0
        stockout_periods = 0
        for t in range(periods):
            qty = pipeline.pop(t, 0.0)
            on_hand += qty
            outstanding -= qty
            d = demand[t]
            prev_back = backlog
            owed = prev_back + d
            ship = min(on_hand, owed)
            on_hand -= ship
            backlog = owed - ship
            filled_now += min(d, max(0.0, ship - prev_back))
            if backlog > 0:
                stockout_periods += 1
            position = on_hand - backlog + outstanding
            if position <= s:
                order = S - position
                orders[t] = order
                if lead == 0:
                    on_hand += order
                else:
                    outstanding += order
                    at = t + lead
                    pipeline[at] = pipeline.get(at, 0.0) + order
            inv_sum += on_hand
            back_sum += backlog

        holding = costs[0] * inv_sum
        fixed = costs[1] * float(np.sum(orders > 0))
        unit = costs[2] * float(np.sum(orders))
        shortage = costs[3] * back_sum
        fields = ["totalCost", "holdingCost", "fixedCost", "unitCost",
                  "shortageCost", "fillRate", "cycleService",
                  "avgInventory", "avgBacklog", "endingInventory",
                  "endingBacklog", "orderCount", "totalOrdered",
                  "stockoutPeriods"]
        row = {
            "totalCost": num(holding + fixed + unit + shortage),
            "holdingCost": num(holding),
            "fixedCost": num(fixed),
            "unitCost": num(unit),
            "shortageCost": num(shortage),
            "fillRate": num(filled_now / np.sum(demand))
            if np.sum(demand) > 0 else num(1.0),
            "cycleService": num(1 - stockout_periods / periods),
            "avgInventory": num(inv_sum / periods),
            "avgBacklog": num(back_sum / periods),
            "endingInventory": num(on_hand),
            "endingBacklog": num(backlog),
            "orderCount": num(np.sum(orders > 0)),
            "totalOrdered": num(np.sum(orders)),
            "stockoutPeriods": num(stockout_periods),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [orders.reshape(-1, 1), info])

    return {"inventorysim": (
        inventorysim,
        "[orders, info] = inventorysim(demand, s, S, lead, initial, "
        "costs)\n"
        "موجودی با سیاست (s,S): هر دوره محموله می‌رسد، تقاضا از موجودی "
        "برآورده می‌شود و کاستی پس‌افت می‌شود، سپس اگر موقعیت موجودی "
        "(موجودی منهای پس‌افت به‌علاوهٔ سفارش در راه) به s یا پایین‌تر "
        "رسیده باشد تا S سفارش داده می‌شود و پس از lead دوره می‌رسد "
        "(lead صفر یعنی تأمین فوری پس از تقاضای همان دوره). costs "
        "بردار [نگهداری هر واحد-دوره، ثابت هر سفارش، هر واحد، کمبود هر "
        "واحد-دوره] است. orders سفارش هر دوره و info هزینهٔ کل و "
        "اجزایش، نرخ تأمین فوری، سطح خدمت دوره‌ای، موجودی و پس‌افت "
        "میانگین و شمار سفارش و دورهٔ کمبود را می‌دهد.\n"
        "مثال: [ord, info] = inventorysim([2 2 2 2], 3, 10, 1, 10, "
        "[1 5 2 10])",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
