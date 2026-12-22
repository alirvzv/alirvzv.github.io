"""Phase 474: unrelated parallel machines (parallelmachine).

parallelmachine(P): P(j,m) is the processing time of job j on
machine m (Inf = job cannot run on that machine).  Each job goes to
exactly one machine; minimise the makespan R||Cmax.

Exact branch and bound over assignments (jobs branched in decreasing
minimum-processing-time order, identical-load symmetry broken, lower
bounds from current loads, remaining minimum work and each remaining
job's earliest possible finish) for up to 24 jobs, node-capped;
greedy multi-start plus move/swap local search supplies the incumbent
and is the solver beyond that size.
"""
import math
import random


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def parallelmachine(it, a):
        if len(a) != 1:
            raise EvalError("parallelmachine یک ورودی می‌خواهد: "
                            "[cmax, info] = parallelmachine(P)")
        try:
            P = np.asarray(H["as_array"](a[0]), dtype=float)
        except Exception:
            raise EvalError("parallelmachine: P باید عددی باشد") \
                from None
        if P.ndim != 2 or P.size == 0 or np.any(np.isnan(P)):
            raise EvalError("parallelmachine: P ماتریس عددی ناتهی است؛ "
                            "Inf یعنی ماشین نامجاز")
        if np.any(P < 0) or np.any(np.all(np.isinf(P), axis=1)):
            raise EvalError("parallelmachine: زمان‌ها نامنفی‌اند و هر "
                            "کار دست‌کم یک ماشین مجاز می‌خواهد")
        J, M = P.shape
        if J > 2000:
            raise EvalError("parallelmachine: حداکثر 2000 کار "
                            "پشتیبانی می‌شود")
        finite = P[np.isfinite(P)]
        integer_data = bool(np.all(finite == np.round(finite)))
        minp = P.min(axis=1)
        root_lb = max(float(minp.max()), float(minp.sum()) / M)
        if integer_data:
            root_lb = math.ceil(root_lb - 1e-9)

        def evaluate(assign):
            loads = np.zeros(M)
            for j in range(J):
                loads[assign[j]] += P[j, assign[j]]
            return float(loads.max()), loads

        def greedy(order):
            loads = np.zeros(M)
            assign = [0] * J
            for j in order:
                m = int(np.argmin(loads + P[j]))
                assign[j] = m
                loads[m] += P[j, m]
            return assign

        orders = [
            list(np.argsort(-minp, kind="stable")),
            list(np.argsort(-np.where(np.isfinite(P), P, 0).max(axis=1),
                            kind="stable")),
            list(range(J)),
        ]
        rng = random.Random(474)
        for _ in range(60):
            o = list(range(J))
            rng.shuffle(o)
            orders.append(o)
        best_assign, best_cmax = None, float("inf")
        for o in orders:
            asg = greedy(o)
            c, _ = evaluate(asg)
            if c < best_cmax:
                best_cmax, best_assign = c, list(asg)

        # Move/swap local search focused on the bottleneck machine.
        def local_search(assign, cmax):
            assign = list(assign)
            for _ in range(200):
                _, loads = evaluate(assign)
                b = int(np.argmax(loads))
                improved = False
                for j in range(J):
                    if assign[j] != b:
                        continue
                    for m in range(M):
                        if m == b or not np.isfinite(P[j, m]):
                            continue
                        cand = list(assign)
                        cand[j] = m
                        c, _ = evaluate(cand)
                        if c < cmax - 1e-9:
                            assign, cmax = cand, c
                            improved = True
                            break
                    if improved:
                        break
                if improved:
                    continue
                for j in range(J):
                    if assign[j] != b:
                        continue
                    for k in range(J):
                        if assign[k] == b:
                            continue
                        m = assign[k]
                        if not (np.isfinite(P[j, m])
                                and np.isfinite(P[k, b])):
                            continue
                        cand = list(assign)
                        cand[j], cand[k] = m, b
                        c, _ = evaluate(cand)
                        if c < cmax - 1e-9:
                            assign, cmax = cand, c
                            improved = True
                            break
                    if improved:
                        break
                if not improved:
                    break
            return assign, cmax

        best_assign, best_cmax = local_search(best_assign, best_cmax)

        optimal = best_cmax <= root_lb + 1e-9
        nodes = 0
        if J <= 24 and not optimal:
            order = list(np.argsort(-minp, kind="stable"))
            suffix_min = np.zeros(J + 1)
            for i in range(J - 1, -1, -1):
                suffix_min[i] = suffix_min[i + 1] + minp[order[i]]
            # Stack: (position, loads tuple, assignment dict-as-list)
            stack = [(0, tuple(np.zeros(M)), [-1] * J)]
            capped = False
            while stack:
                i, loads, assign = stack.pop()
                nodes += 1
                if nodes > 800000:
                    capped = True
                    break
                if i == J:
                    c = max(loads)
                    if c < best_cmax - 1e-9:
                        best_cmax, best_assign = c, list(assign)
                    continue
                lb = max(loads)
                lb = max(lb, (sum(loads) + suffix_min[i]) / M)
                for t in range(i, J):
                    j = order[t]
                    lb = max(lb, min(loads[m] + P[j, m]
                                     for m in range(M)
                                     if np.isfinite(P[j, m])))
                if integer_data:
                    lb = math.ceil(lb - 1e-9)
                if lb >= best_cmax - 1e-9:
                    continue
                j = order[i]
                cands = sorted(
                    (loads[m] + P[j, m], m) for m in range(M)
                    if np.isfinite(P[j, m]))
                seen_loads = set()
                branches = []
                for new_load, m in cands:
                    if loads[m] in seen_loads:
                        continue  # symmetry: equal loads interchangeable
                    seen_loads.add(loads[m])
                    if new_load >= best_cmax - 1e-9 and i + 1 < J:
                        continue
                    branches.append((new_load, m))
                for new_load, m in reversed(branches):
                    nl = list(loads)
                    nl[m] = new_load
                    na = list(assign)
                    na[j] = m
                    stack.append((i + 1, tuple(nl), na))
            optimal = not capped

        cmax, loads = evaluate(best_assign)
        fields = ["cmax", "assignment", "loads", "lowerBound", "gap",
                  "optimal", "nodes"]
        row = {
            "cmax": num(cmax),
            "assignment": np.array([m + 1 for m in best_assign],
                                   dtype=float).reshape(1, -1),
            "loads": loads.reshape(1, -1),
            "lowerBound": num(root_lb),
            "gap": num(max(0.0, (cmax - root_lb) / cmax)
                       if cmax > 0 else 0.0),
            "optimal": H["logical_scalar"](bool(optimal)),
            "nodes": num(nodes),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(cmax), info])

    return {"parallelmachine": (
        parallelmachine,
        "[cmax, info] = parallelmachine(P)\n"
        "ماشین‌های موازی نامرتبط: P(j,m) زمان کار j روی ماشین m است و "
        "Inf یعنی آن ماشین برای کار نامجاز است؛ هر کار به یک ماشین "
        "می‌رود و زمان اتمام کل کمینه می‌شود. تا ۲۴ کار شاخه‌وکران "
        "دقیق روی تخصیص‌ها و پس از آن ابتکاری چندشروعی با جست‌وجوی "
        "محلی جابه‌جایی و تعویض. info تخصیص هر کار، بار هر ماشین، "
        "کران پایین، شکاف و پرچم بهینگی را می‌دهد.\n"
        "مثال: [cmax, info] = parallelmachine([4 6; 3 2; 5 5; 2 7])",
        (1, 2), "جعبه‌ابزار مهندسی صنایع")}
