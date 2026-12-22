"""Phase 452: serial supply chain with bullwhip measurement.

Each echelon runs an order-up-to policy whose level is re-estimated
every period from a moving-average forecast of the demand it sees:
S = (lead + 1) * forecast + safety.  That forecast updating is the
classic Chen et al. bullwhip mechanism, so order variance grows
upstream.  Within a period, echelons act downstream to upstream: the
retailer meets external demand and orders, that order is the next
echelon's demand in the same period, and shipments arrive after the
receiving echelon's lead time.  Unfilled demand backlogs; inventory
position counts on-hand minus backlog plus outstanding orders.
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
            raise EvalError(f"supplychainsim: {what} باید عددی باشد") \
                from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"supplychainsim: {what} بردار عددی ناتهی "
                            "و متناهی است")
        return a.ravel()

    def supplychainsim(it, a):
        if not 3 <= len(a) <= 5:
            raise EvalError("supplychainsim سه تا پنج ورودی می‌خواهد: "
                            "[orders, info] = supplychainsim(demand, "
                            "leadTimes, safetyStock, window, costs)")
        demand = vec(a[0], "demand")
        lead = vec(a[1], "leadTimes")
        safety = vec(a[2], "safetyStock")
        periods = len(demand)
        echelons = len(lead)
        if np.any(demand < 0):
            raise EvalError("supplychainsim: تقاضا منفی نمی‌شود")
        if np.any(lead < 1) or np.any(lead != np.floor(lead)):
            raise EvalError("supplychainsim: زمان تأمین هر سطح عدد "
                            "صحیح دست‌کم 1 دوره است")
        lead = lead.astype(int)
        if safety.size == 1:
            safety = np.full(echelons, safety[0])
        elif len(safety) != echelons:
            raise EvalError("supplychainsim: safetyStock اسکالر یا "
                            "هم‌طول سطوح است")
        if np.any(safety < 0):
            raise EvalError("supplychainsim: موجودی اطمینان منفی "
                            "نمی‌شود")
        window = 5.0
        if len(a) >= 4:
            w = vec(a[3], "window")
            if w.size != 1:
                raise EvalError("supplychainsim: window اسکالر است")
            window = w[0]
        if window < 1 or window != int(window):
            raise EvalError("supplychainsim: window (پنجرهٔ پیش‌بینی) "
                            "عدد صحیح مثبت است")
        window = int(window)
        costs = np.zeros(2)
        if len(a) == 5:
            costs = vec(a[4], "costs")
            if len(costs) != 2 or np.any(costs < 0):
                raise EvalError("supplychainsim: costs بردار "
                                "[نگهداری، کمبود] نامنفی است")

        on_hand = (lead + 1) * demand[0] + safety
        backlog = np.zeros(echelons)
        outstanding = np.zeros(echelons)
        pipeline = [dict() for _ in range(echelons)]  # arrival -> qty
        seen = [[] for _ in range(echelons)]          # demand history
        orders = np.zeros((periods, echelons))
        inv_sum = np.zeros(echelons)
        back_sum = np.zeros(echelons)
        filled_now = 0.0
        for t in range(periods):
            for e in range(echelons):
                qty = pipeline[e].pop(t, 0.0)
                on_hand[e] += qty
                outstanding[e] -= qty
            d = demand[t]
            for e in range(echelons):
                seen[e].append(d)
                prev_back = backlog[e]
                owed = prev_back + d
                ship = min(on_hand[e], owed)
                on_hand[e] -= ship
                backlog[e] = owed - ship
                if e == 0:
                    filled_now += min(d, max(0.0, ship - prev_back))
                elif ship > 0:
                    at = t + lead[e - 1]
                    pipeline[e - 1][at] = \
                        pipeline[e - 1].get(at, 0.0) + ship
                forecast = float(np.mean(seen[e][-window:]))
                level = (lead[e] + 1) * forecast + safety[e]
                position = on_hand[e] - backlog[e] + outstanding[e]
                order = max(0.0, level - position)
                orders[t, e] = order
                outstanding[e] += order
                if e == echelons - 1 and order > 0:
                    at = t + lead[e]
                    pipeline[e][at] = pipeline[e].get(at, 0.0) + order
                d = order
            inv_sum += on_hand
            back_sum += backlog

        demand_var = float(np.var(demand))
        order_var = np.var(orders, axis=0)
        if demand_var > 0:
            bullwhip = order_var / demand_var
        else:
            bullwhip = np.where(order_var > 0, np.inf, 1.0)
        total_cost = float(costs[0] * np.sum(inv_sum)
                           + costs[1] * np.sum(back_sum))
        fields = ["bullwhip", "orderVar", "demandVar", "fillRate",
                  "avgInventory", "avgBacklog", "totalCost",
                  "endingBacklog"]
        row = {
            "bullwhip": bullwhip.reshape(1, -1),
            "orderVar": order_var.reshape(1, -1),
            "demandVar": num(demand_var),
            "fillRate": num(filled_now / np.sum(demand))
            if np.sum(demand) > 0 else num(1.0),
            "avgInventory": (inv_sum / periods).reshape(1, -1),
            "avgBacklog": (back_sum / periods).reshape(1, -1),
            "totalCost": num(total_cost),
            "endingBacklog": backlog.reshape(1, -1),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [orders, info])

    return {"supplychainsim": (
        supplychainsim,
        "[orders, info] = supplychainsim(demand, leadTimes, "
        "safetyStock, window, costs)\n"
        "زنجیرهٔ تأمین سری با اثر شلاق چرمی: هر سطح سیاست سفارش تا سطح "
        "دارد و سطحش هر دوره از پیش‌بینی میانگین متحرک تقاضای دیده‌شده "
        "در پنجرهٔ window بازبرآورد می‌شود: سطح = (lead+1)×پیش‌بینی + "
        "موجودی اطمینان؛ همین به‌روزرسانی پیش‌بینی سازوکار کلاسیک "
        "شلاق چرمی است. در هر دوره سطوح از پایین‌دست به بالادست عمل "
        "می‌کنند، سفارش هر سطح تقاضای سطح بالاتر در همان دوره است و "
        "محموله پس از زمان تأمین سطح گیرنده می‌رسد؛ تقاضای برآورده‌نشده "
        "پس‌افت می‌شود. orders سفارش هر دوره و سطح و info نسبت واریانس "
        "سفارش به تقاضا (شلاق چرمی) هر سطح، نرخ تأمین فوری، موجودی و "
        "پس‌افت میانگین و هزینهٔ کل با costs = [نگهداری، کمبود] را "
        "می‌دهد.\n"
        "مثال: [ord, info] = supplychainsim([10 12 9 11 10 13 8 12], "
        "[1 2], 5, 3)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
