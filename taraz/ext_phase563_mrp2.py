"""Phase 563: mrp2 -- multi-level MRP with lot-sizing rules.

Stronger than the core mrp: safety stock, scrap/yield inflation,
scheduled receipts, per-item lot-sizing (1 lot-for-lot, 2 fixed order
quantity, 3 period order quantity, 4 EOQ multiples, 5 least unit
cost, 6 part-period balancing, 7 Wagner-Whitin exact DP), low-level
code processing order, past-due release exceptions and a setup +
holding + unit cost summary.  bom(i,j) = units of item j per unit of
item i; component gross requirements come from parent planned order
releases.  Releases before period 1 are clamped into period 1 and
reported in info.pastDue.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "جعبه‌ابزار مهندسی صنایع"
    OPTS = ["SafetyStock", "Scrap", "Scheduled", "LotRule", "LotSize",
            "SetupCost", "HoldingCost", "UnitCost"]

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"mrp2: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"mrp2: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"mrp2: {what} ماتریس متناهی ناتهی است")
        return a

    def lot_size(net, rule, size, setup, hold):
        """Planned receipts covering net requirements net[0..T-1]."""
        T = net.size
        rec = np.zeros(T)
        nz = np.flatnonzero(net > 1e-9)
        if nz.size == 0:
            return rec
        if rule == 1:                       # lot-for-lot
            return net.copy()
        if rule in (2, 4):                  # FOQ / EOQ multiples
            q = size
            if rule == 4:
                avg = net.sum() / T
                q = np.sqrt(2 * avg * setup / hold) if hold > 0 else net.sum()
            if q <= 0:
                raise EvalError("mrp2: LotSize برای قاعدهٔ FOQ مثبت است")
            carry = 0.0
            for t in range(T):
                carry -= net[t]
                if carry < -1e-9:
                    lots = np.ceil(-carry / q)
                    rec[t] = lots * q
                    carry += rec[t]
            return rec
        if rule == 3:                       # period order quantity
            p = int(round(size))
            if p < 1:
                raise EvalError("mrp2: LotSize برای POQ شمار دورهٔ مثبت است")
            t = 0
            while t < T:
                if net[t] > 1e-9:
                    rec[t] = net[t:t + p].sum()
                    t += p
                else:
                    t += 1
            return rec
        if rule in (5, 6):                  # LUC / PPB greedy lots
            epp = setup / hold if hold > 0 else np.inf
            t = int(nz[0])
            while t < T:
                if net[t] <= 1e-9:
                    t += 1
                    continue
                qty, part_periods, end = net[t], 0.0, t
                while end + 1 < T:
                    nxt = end + 1
                    add_pp = net[nxt] * (nxt - t)
                    if rule == 5:
                        cur = (setup + hold * part_periods) / qty
                        new = (setup + hold * (part_periods + add_pp)) / \
                            (qty + net[nxt])
                        if net[nxt] > 1e-9 and new > cur:
                            break
                    else:
                        if part_periods + add_pp > epp and \
                                abs(part_periods + add_pp - epp) > \
                                abs(part_periods - epp):
                            break
                    part_periods += add_pp
                    qty += net[nxt]
                    end = nxt
                rec[t] = qty
                t = end + 1
            return rec
        # rule 7: Wagner-Whitin exact DP over periods with demand.
        # F[t] = min cost covering periods t..T-1 (0-indexed), a lot
        # ordered at t may cover t..e.
        F = np.zeros(T + 1)
        choice = np.zeros(T, dtype=int)
        for t in range(T - 1, -1, -1):
            if net[t] <= 1e-9:
                F[t] = F[t + 1]
                choice[t] = t
                continue
            best, best_e = np.inf, t
            qty, pp = 0.0, 0.0
            for e in range(t, T):
                pp += net[e] * (e - t)
                qty += net[e]
                cost = setup + hold * pp + F[e + 1]
                if cost < best - 1e-12:
                    best, best_e = cost, e
            F[t] = best
            choice[t] = best_e
        t = 0
        while t < T:
            if net[t] <= 1e-9:
                t += 1
                continue
            e = choice[t]
            rec[t] = net[t:e + 1].sum()
            t = e + 1
        return rec

    def mrp2(it, a):
        if len(a) < 4:
            raise EvalError("mrp2: [rel, rec, proj, info] = mrp2(demand, "
                            "bom, lead, onhand, ...)")
        demand = mat(a[0], "demand (کالا × دوره)")
        bom = mat(a[1], "bom")
        n, T = demand.shape
        if bom.shape != (n, n):
            raise EvalError(f"mrp2: bom باید {n}×{n} باشد")
        if n > 200 or T > 260:
            raise EvalError("mrp2: حداکثر 200 کالا و 260 دوره")
        if np.any(demand < 0) or np.any(bom < 0):
            raise EvalError("mrp2: تقاضا و ضرایب bom نامنفی‌اند")
        if np.any(np.diag(bom) != 0):
            raise EvalError("mrp2: قطر bom باید صفر باشد (کالا جزء خودش نیست)")

        def vec(v, what, integer=False):
            x = mat(v, what).ravel()
            if x.size == 1:
                x = np.full(n, x[0])
            if x.size != n:
                raise EvalError(f"mrp2: {what} اسکالر یا بردار {n} کالایی است")
            if integer and np.any(x != np.round(x)):
                raise EvalError(f"mrp2: {what} باید صحیح باشد")
            return x

        lead = vec(a[2], "lead", integer=True)
        onhand = vec(a[3], "onhand")
        if np.any(lead < 0) or np.any(onhand < 0):
            raise EvalError("mrp2: lead و onhand نامنفی‌اند")
        opts = H["name_value"]("mrp2", list(a[4:]), OPTS)
        safety = vec(opts["SafetyStock"], "SafetyStock") \
            if "SafetyStock" in opts else np.zeros(n)
        scrap = vec(opts["Scrap"], "Scrap") if "Scrap" in opts else np.zeros(n)
        rule = vec(opts["LotRule"], "LotRule", integer=True) \
            if "LotRule" in opts else np.ones(n)
        lotsize = vec(opts["LotSize"], "LotSize") \
            if "LotSize" in opts else np.zeros(n)
        setup_c = vec(opts["SetupCost"], "SetupCost") \
            if "SetupCost" in opts else np.zeros(n)
        hold_c = vec(opts["HoldingCost"], "HoldingCost") \
            if "HoldingCost" in opts else np.zeros(n)
        unit_c = vec(opts["UnitCost"], "UnitCost") \
            if "UnitCost" in opts else np.zeros(n)
        sched = np.zeros((n, T))
        if "Scheduled" in opts:
            sched = mat(opts["Scheduled"], "Scheduled")
            if sched.shape != (n, T):
                raise EvalError(f"mrp2: Scheduled باید {n}×{T} باشد")
        if np.any(safety < 0) or np.any(sched < 0):
            raise EvalError("mrp2: SafetyStock و Scheduled نامنفی‌اند")
        if np.any((scrap < 0) | (scrap >= 1)):
            raise EvalError("mrp2: Scrap کسر ضایعات میان 0 و کمتر از 1 است")
        if np.any((rule < 1) | (rule > 7)):
            raise EvalError("mrp2: LotRule میان 1 و 7 است: 1 LFL، 2 FOQ، "
                            "3 POQ، 4 EOQ، 5 LUC، 6 PPB، 7 Wagner-Whitin")
        for nm, v in (("LotSize", lotsize), ("SetupCost", setup_c),
                      ("HoldingCost", hold_c), ("UnitCost", unit_c)):
            if np.any(v < 0):
                raise EvalError(f"mrp2: {nm} نامنفی است")

        # Low-level codes by iterative relaxation; a cycle never settles.
        llc = np.zeros(n, dtype=int)
        for _ in range(n + 1):
            moved = False
            for i in range(n):
                for j in np.flatnonzero(bom[i] > 0):
                    if llc[j] < llc[i] + 1:
                        llc[j] = llc[i] + 1
                        moved = True
            if not moved:
                break
        else:
            raise EvalError("mrp2: bom چرخه دارد؛ درخت محصول باید بی‌چرخه باشد")
        if llc.max() >= n:
            raise EvalError("mrp2: bom چرخه دارد؛ درخت محصول باید بی‌چرخه باشد")

        gross = demand.copy()
        net_all = np.zeros((n, T))
        rec_all = np.zeros((n, T))
        rel_all = np.zeros((n, T))
        proj_all = np.zeros((n, T))
        past_due = np.zeros((n, T))
        for i in np.argsort(llc, kind="stable"):
            # Net requirements assuming lot-for-lot receipts.
            avail = onhand[i]
            net = np.zeros(T)
            for t in range(T):
                avail += sched[i, t] - gross[i, t]
                if avail < safety[i]:
                    net[t] = (safety[i] - avail) / (1 - scrap[i])
                    avail = safety[i]
            net_all[i] = net
            rec = lot_size(net, int(rule[i]), lotsize[i],
                           setup_c[i], hold_c[i])
            rec_all[i] = rec
            avail = onhand[i]
            for t in range(T):
                avail += sched[i, t] + rec[t] * (1 - scrap[i]) - gross[i, t]
                proj_all[i, t] = avail
            rel = np.zeros(T)
            for t in range(T):
                if rec[t] > 0:
                    rt = t - int(lead[i])
                    if rt < 0:
                        past_due[i, t] += rec[t]
                        rt = 0
                    rel[rt] += rec[t]
            rel_all[i] = rel
            for j in np.flatnonzero(bom[i] > 0):
                gross[j] += bom[i, j] * rel
        orders = (rec_all > 1e-9).sum(axis=1)
        setup_total = float(np.dot(setup_c, orders))
        hold_total = float(np.sum(hold_c[:, None] *
                                  np.maximum(proj_all, 0)))
        unit_total = float(np.sum(unit_c[:, None] * rec_all))
        fields = ["gross", "net", "pastDue", "lowLevel", "orders",
                  "SetupCost", "HoldingCost", "UnitCost", "TotalCost"]
        info = H["StructArray"](fields, [[{
            "gross": gross, "net": net_all, "pastDue": past_due,
            "lowLevel": (llc + 1).reshape(1, -1).astype(float),
            "orders": orders.reshape(1, -1).astype(float),
            "SetupCost": np.array([[setup_total]]),
            "HoldingCost": np.array([[hold_total]]),
            "UnitCost": np.array([[unit_total]]),
            "TotalCost": np.array([[setup_total + hold_total + unit_total]]),
        }]])
        return H["multi_out"](it, [rel_all, rec_all, proj_all, info])

    help_text = (
        "[rel, rec, proj, info] = mrp2(demand, bom, lead, onhand, 'SafetyStock', s, 'LotRule', r, ...)\n"
        "برنامه‌ریزی نیازمندی مواد چندسطحی قوی‌تر از mrp: demand تقاضای مستقل کالا×دوره، "
        "bom(i,j) شمار واحد کالای j در هر واحد کالای i، lead زمان تأمین و onhand موجودی آغازین. "
        "گزینه‌ها (اسکالر یا بردار هر کالا): SafetyStock موجودی ایمنی، Scrap کسر ضایعات (دریافت "
        "برنامه‌ریزی‌شده به نسبت 1/(1-Scrap) باد می‌کند)، Scheduled دریافت قطعی کالا×دوره، LotRule "
        "قاعدهٔ اندازهٔ دسته (1 دسته‌به‌اندازهٔ نیاز، 2 مقدار ثابت FOQ، 3 دورهٔ ثابت POQ، 4 مضرب "
        "EOQ، 5 کمترین هزینهٔ واحد LUC، 6 موازنهٔ جزء-دوره PPB، 7 واگنر-ویتین دقیق)، LotSize "
        "مقدار FOQ یا شمار دورهٔ POQ، و SetupCost و HoldingCost و UnitCost برای هزینهٔ info. "
        "rel رهاسازی و rec دریافت برنامه‌ریزی‌شده و proj موجودی پیش‌بینی‌شده است؛ رهاسازی پیش از "
        "دورهٔ 1 در دورهٔ 1 فشرده و در info.pastDue گزارش می‌شود و info.lowLevel کد سطح پایین است.\n"
        "مثال: [rel, rec, proj, info] = mrp2([0 0 0 10 0; 0 0 0 0 0], [0 2; 0 0], [1 2], [0 5], 'SafetyStock', [0 3])")
    return {"mrp2": (mrp2, help_text, (-1, 4), CAT)}
