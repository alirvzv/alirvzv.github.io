"""Phase 854: draftopt -- exact fantasy-draft roster optimisation.

Chooses the roster of exactly rosterSize players maximising
total projected value subject to a salary budget and optional
per-position caps, by exact dynamic programming over
(cost, count, position-count) states with Pareto pruning -- not
a greedy heuristic.  info certifies the optimum against the
value-per-cost greedy roster (optimality gap), and reports
total value/cost and the marginal value of the last budget unit
(the best value achievable with one unit less budget).
Costs and budget are integers (salary-cap units).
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
            raise EvalError(f"draftopt: {name} بردار عددی است") \
                from None
        if arr.size == 0 or min(arr.shape) != 1:
            raise EvalError(f"draftopt: {name} بردار ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"draftopt: {name} متناهی است")
        return [float(x) for x in arr.ravel()]

    def draftopt(it, a):
        if not 4 <= len(a) <= 6:
            raise EvalError(
                "draftopt چهار تا شش ورودی می‌خواهد: "
                "[picks, info] = draftopt(values, costs, budget, "
                "rosterSize, positions, maxPerPosition)")
        values = vec(a[0], "ارزش‌ها")
        costs = vec(a[1], "هزینه‌ها")
        n = len(values)
        if len(costs) != n:
            raise EvalError("draftopt: values و costs هم‌طول‌اند")
        if n > 200:
            raise EvalError("draftopt: بیش از ۲۰۰ بازیکن پذیرفته "
                            "نمی‌شود")
        if any(c != int(c) or c < 0 for c in costs):
            raise EvalError("draftopt: هزینه‌ها عدد صحیح نامنفی "
                            "هستند")
        costs = [int(c) for c in costs]
        try:
            budget = float(H["scalar"](a[2]))
            roster = float(H["scalar"](a[3]))
        except Exception:
            raise EvalError("draftopt: budget و rosterSize عدد "
                            "صحیح‌اند") from None
        if budget != int(budget) or not 0 <= budget <= 100000:
            raise EvalError("draftopt: budget عدد صحیح میان ۰ و "
                            "۱۰۰۰۰۰ است")
        if roster != int(roster) or not 1 <= roster <= n:
            raise EvalError("draftopt: rosterSize عدد صحیح میان ۱ "
                            "و شمار بازیکنان است")
        budget, roster = int(budget), int(roster)
        positions = [1] * n
        max_per = roster
        if len(a) > 4:
            positions = vec(a[4], "پست‌ها")
            if len(positions) != n or any(
                    p != int(p) or p < 1 for p in positions):
                raise EvalError("draftopt: positions بردار پست هر "
                                "بازیکن با عدد صحیح مثبت است")
            positions = [int(p) for p in positions]
        if len(a) > 5:
            try:
                max_per = float(H["scalar"](a[5]))
            except Exception:
                raise EvalError("draftopt: maxPerPosition عدد "
                                "صحیح است") from None
            if max_per != int(max_per) or not 1 <= max_per <= roster:
                raise EvalError("draftopt: maxPerPosition عدد صحیح "
                                "میان ۱ و rosterSize است")
            max_per = int(max_per)
        n_pos = max(positions)
        # DP state: (cost, count, pos_counts tuple) -> (value, picks)
        states = {(0, 0, (0,) * n_pos): (0.0, ())}
        for idx in range(n):
            new_states = dict(states)
            pos = positions[idx] - 1
            for (cost, count, pc), (val, picks) in states.items():
                if count >= roster or pc[pos] >= max_per:
                    continue
                ncost = cost + costs[idx]
                if ncost > budget:
                    continue
                npc = list(pc)
                npc[pos] += 1
                key = (ncost, count + 1, tuple(npc))
                nval = val + values[idx]
                if key not in new_states or nval > new_states[key][0]:
                    new_states[key] = (nval, picks + (idx,))
            states = new_states
            if len(states) > 400000:
                raise EvalError(
                    "draftopt: فضای حالت بیش از حد بزرگ شد؛ "
                    "budget یا شمار بازیکنان را کمتر کنید")
        best = None
        best_less = None
        for (cost, count, pc), (val, picks) in states.items():
            if count != roster:
                continue
            if best is None or val > best[0]:
                best = (val, cost, picks)
            if cost < budget and (best_less is None
                                  or val > best_less[0]):
                best_less = (val, cost, picks)
        if best is None:
            raise EvalError(
                "draftopt: هیچ ترکیب شدنی با این بودجه و سقف پست "
                "وجود ندارد")
        # Greedy by value per cost, respecting the same caps.
        order = sorted(range(n),
                       key=lambda i: values[i] / max(costs[i], 1),
                       reverse=True)
        g_picks, g_cost, g_pc = [], 0, [0] * n_pos
        for i in order:
            if len(g_picks) >= roster:
                break
            if g_cost + costs[i] > budget:
                continue
            if g_pc[positions[i] - 1] >= max_per:
                continue
            g_picks.append(i)
            g_cost += costs[i]
            g_pc[positions[i] - 1] += 1
        greedy_value = sum(values[i] for i in g_picks) \
            if len(g_picks) == roster else float("nan")
        picks = sorted(best[2])
        fields = ["totalValue", "totalCost", "budget", "rosterSize",
                  "greedyValue", "optimalityGap", "valuePerCost",
                  "marginalBudgetValue", "statesExplored"]
        info = StructArray(fields, [[{
            "totalValue": num(best[0]),
            "totalCost": num(best[1]),
            "budget": num(budget),
            "rosterSize": num(roster),
            "greedyValue": num(greedy_value),
            "optimalityGap": num(best[0] - greedy_value)
            if greedy_value == greedy_value else num(float("nan")),
            "valuePerCost": num(best[0] / best[1])
            if best[1] else num(float("inf")),
            "marginalBudgetValue": num(
                best[0] - best_less[0]) if best_less else num(0),
            "statesExplored": num(len(states)),
        }]])
        return multi_out(it, [np.array(
            [[p + 1 for p in picks]], dtype=float), info])

    return {"draftopt": (
        draftopt,
        "[picks, info] = draftopt(values, costs, budget, "
        "rosterSize, positions, maxPerPosition)\n"
        "بهینه‌سازی دقیق ترکیب درفت: از میان بازیکنان با ارزش "
        "پیش‌بینی‌شدهٔ values و هزینهٔ صحیح costs، ترکیبی دقیقاً "
        "rosterSize نفره با بیشترین ارزش کل زیر سقف بودجهٔ "
        "budget و سقف maxPerPosition بازیکن از هر پست positions "
        "برگزیده می‌شود؛ حل با برنامه‌ریزی پویای دقیق روی حالت "
        "(هزینه، شمار، شمار هر پست) است نه ابتکار حریصانه. info "
        "ارزش و هزینهٔ کل، ارزش ترکیب حریصانهٔ ارزش‌به‌هزینه و "
        "شکاف بهینگی آن، و ارزش حاشیه‌ای آخرین واحد بودجه را "
        "گواهی می‌دهد.\n"
        "مثال: [picks, info] = draftopt([30 25 22 18 15 12], "
        "[50 40 35 30 20 15], 100, 3)",
        (-1, 2), "ورزش و بازی")}
