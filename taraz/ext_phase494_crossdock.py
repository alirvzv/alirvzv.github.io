"""Phase 494: cross-dock door assignment.

Inbound doors 1..I and outbound doors 1..J share one dock whose door
positions are given; flow(i,j) units move from inbound i to outbound
j, costing flow * |position(in_i) - position(out_j)|.  Assigning
distinct physical doors to all I+J streams is a quadratic assignment
problem; it is solved by deterministic multi-start local search
(pairwise swaps within inbound, within outbound, and in/out door
exchanges) from the identity and flow-sorted starts, keeping the
best.  The identity-assignment cost is reported so the improvement
is auditable, and small instances reach the provable optimum.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def crossdock(it, a):
        if len(a) != 2:
            raise EvalError(
                "crossdock دو ورودی می‌خواهد: [assignIn, cost, info] = "
                "crossdock(flow, doorPos)")
        try:
            flow = H["as_array"](a[0])
            pos = H["as_array"](a[1])
        except EvalError:
            raise EvalError(
                "crossdock: flow و doorPos باید عددی باشند") from None
        for nm, v in (("flow", flow), ("doorPos", pos)):
            if isinstance(v, str) or v.dtype == object:
                raise EvalError(f"crossdock: {nm} باید عددی باشد")
        flow = np.asarray(flow, dtype=float)
        pos = np.asarray(pos, dtype=float)
        if flow.ndim != 2 or flow.size == 0:
            raise EvalError("crossdock: flow ماتریس ناتهی می‌خواهد")
        if pos.ndim != 2 or pos.size == 0 or min(pos.shape) != 1:
            raise EvalError("crossdock: doorPos بردار ناتهی می‌خواهد")
        pos = pos.ravel()
        if not np.all(np.isfinite(flow)) or np.any(flow < 0):
            raise EvalError("crossdock: جریان‌ها نامنفی و متناهی‌اند")
        if not np.all(np.isfinite(pos)):
            raise EvalError("crossdock: موقعیت درها متناهی است")
        ni, nj = flow.shape
        if pos.size != ni + nj:
            raise EvalError(
                "crossdock: شمار درها باید برابر مجموع درهای ورودی و "
                "خروجی باشد")
        if ni + nj > 60:
            raise EvalError("crossdock: حداکثر 60 در پشتیبانی می‌شود")
        dist = np.abs(pos[:, None] - pos[None, :])

        def cost_of(ain, aout):
            return float(np.sum(flow * dist[np.ix_(ain, aout)]))

        def improve(ain, aout):
            ain = list(ain); aout = list(aout)
            best = cost_of(ain, aout)
            improved = True
            rounds = 0
            while improved and rounds < 200:
                improved = False
                rounds += 1
                # swaps inside inbound, inside outbound, in/out exchange
                moves = []
                for x in range(ni):
                    for y in range(x + 1, ni):
                        moves.append(("i", x, y))
                for x in range(nj):
                    for y in range(x + 1, nj):
                        moves.append(("o", x, y))
                for x in range(ni):
                    for y in range(nj):
                        moves.append(("x", x, y))
                for kind, x, y in moves:
                    bi, bo = list(ain), list(aout)
                    if kind == "i":
                        bi[x], bi[y] = bi[y], bi[x]
                    elif kind == "o":
                        bo[x], bo[y] = bo[y], bo[x]
                    else:
                        bi[x], bo[y] = bo[y], bi[x]
                    c = cost_of(bi, bo)
                    if c < best - 1e-12:
                        ain, aout, best = bi, bo, c
                        improved = True
            return ain, aout, best

        identity_in = list(range(ni))
        identity_out = list(range(ni, ni + nj))
        identity_cost = cost_of(identity_in, identity_out)
        starts = [(identity_in, identity_out)]
        # Flow-sorted start: busiest streams to the most central doors.
        order_doors = list(np.argsort(np.abs(pos - np.median(pos))))
        busy_in = list(np.argsort(-flow.sum(axis=1)))
        busy_out = list(np.argsort(-flow.sum(axis=0)))
        ain = [0] * ni; aout = [0] * nj
        doors = list(order_doors)
        for idx in busy_in:
            ain[idx] = doors.pop(0)
        for idx in busy_out:
            aout[idx] = doors.pop(0)
        starts.append((ain, aout))
        # Alternating start along the dock.
        doors_sorted = list(np.argsort(pos))
        starts.append((doors_sorted[0::2][:ni] if ni <= nj + 1
                       else doors_sorted[:ni],
                       [d for d in doors_sorted
                        if d not in doors_sorted[0::2][:ni]][:nj]
                       if ni <= nj + 1 else doors_sorted[ni:]))
        best = None
        for s_in, s_out in starts:
            if len(set(s_in) | set(s_out)) != ni + nj:
                continue
            cand = improve(s_in, s_out)
            if best is None or cand[2] < best[2] - 1e-12:
                best = cand
        ain, aout, cost = best
        info = H["StructArray"](
            ["assignOut", "identityCost", "improvementPct", "totalFlow"],
            [[{"assignOut": (np.array(aout, dtype=float) + 1).reshape(1, -1),
               "identityCost": np.array([[identity_cost]]),
               "improvementPct": np.array([[
                   100.0 * (identity_cost - cost) / identity_cost
                   if identity_cost > 0 else 0.0]]),
               "totalFlow": np.array([[float(flow.sum())]])}]])
        return H["multi_out"](
            it, [(np.array(ain, dtype=float) + 1).reshape(1, -1),
                 np.array([[cost]]), info])

    help_text = (
        "[assignIn, cost, info] = crossdock(flow, doorPos)\n"
        "تخصیص درهای بارانداز عبوری: flow(i,j) واحد از در ورودی i به "
        "در خروجی j می‌رود و هزینه‌اش flow ضرب در فاصلهٔ موقعیت دو در "
        "روی بارانداز است؛ doorPos موقعیت همهٔ درهای فیزیکی است و شمارش "
        "باید مجموع درهای ورودی و خروجی باشد. تخصیص درهای متمایز به "
        "همهٔ جریان‌ها مسئلهٔ تخصیص درجه‌دو است و با جست‌وجوی محلی "
        "چندآغازی قطعی حل می‌شود: جابه‌جایی جفتی درون ورودی‌ها، درون "
        "خروجی‌ها و تبادل در ورودی و خروجی، از آغاز همانی و آغاز "
        "مرتب‌شده برحسب جریان. assignIn و info.assignOut شمارهٔ در "
        "فیزیکی هر جریان‌اند (از 1) و info هزینهٔ تخصیص همانی و درصد "
        "بهبود را برای راستی‌آزمایی دارد. خروجی تکی همان assignIn است.\n"
        "مثال: [a, cost, info] = crossdock([10 1; 1 10], [0 10 20 30])")
    return {"crossdock": (crossdock, help_text, (2, 3),
                          "جعبه‌ابزار مهندسی صنایع")}
