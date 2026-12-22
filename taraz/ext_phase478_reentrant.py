"""Phase 478: reentrant flow line (reentrant).

reentrant(P, layers): P(j,m) is job j's processing time on machine
m in each layer; every job passes through machines 1..M, then again
1..M, for `layers` layers (semiconductor fabs, test-and-rework
lines).  Alternatively reentrant(P, pattern) with P of size J x K
and pattern a length-K machine sequence repeated by every job.

Exact branch and bound over operation orderings (serial schedule
generation, job-chain and machine-load lower bounds) up to 18
operations; dispatch rules that respect layer priority (earlier
layers first, most-work-remaining, earliest start) plus seeded GRASP
beyond that.
"""
import random


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"reentrant: {what} باید عددی باشد") \
                from None
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"reentrant: {what} ماتریس عددی ناتهی و "
                            "متناهی است")
        return a

    def reentrant(it, a):
        if len(a) != 2:
            raise EvalError("reentrant دو ورودی می‌خواهد: "
                            "[cmax, info] = reentrant(P, layers)")
        P = mat(a[0], "P")
        second = mat(a[1], "layers")
        if np.any(P < 0):
            raise EvalError("reentrant: زمان پردازش نامنفی است")
        J = P.shape[0]
        if second.size == 1:
            layers = float(second.ravel()[0])
            if layers < 1 or layers != int(layers) or layers > 50:
                raise EvalError("reentrant: layers عدد صحیح میان 1 و "
                                "50 است")
            layers = int(layers)
            M = P.shape[1]
            route = list(range(M)) * layers
            proc = np.tile(P, (1, layers))
        else:
            if min(second.shape) != 1 or second.size != P.shape[1]:
                raise EvalError("reentrant: ورودی دوم یا اسکالر layers "
                                "است یا بردار الگوی ماشین‌ها به طول "
                                "ستون‌های P")
            pat = second.ravel()
            if np.any(pat < 1) or np.any(pat != np.round(pat)):
                raise EvalError("reentrant: الگو شمارهٔ ماشین صحیح "
                                "مثبت است")
            route = [int(x) - 1 for x in pat]
            M = max(route) + 1
            proc = P
            layers = 0
        K = len(route)
        if J * K > 600:
            raise EvalError("reentrant: حداکثر 600 عملیات پشتیبانی "
                            "می‌شود")
        chain = np.zeros((J, K + 1))
        for k in range(K - 1, -1, -1):
            chain[:, k] = proc[:, k] + chain[:, k + 1]
        machine_load = np.zeros(M)
        for k in range(K):
            machine_load[route[k]] += proc[:, k].sum()
        # Head/tail sharpened machine bound.
        lb = float(max(chain[:, 0].max(), machine_load.max()))
        for m in range(M):
            ks = [k for k in range(K) if route[k] == m]
            head = min(float(chain[j, 0] - chain[j, ks[0]])
                       for j in range(J))
            tail = min(float(chain[j, ks[-1] + 1]) for j in range(J))
            lb = max(lb, head + float(machine_load[m]) + tail)

        def simulate(order):
            prog = [0] * J
            ready = [0.0] * J
            avail = [0.0] * M
            starts = {}
            cmax = 0.0
            for j in order:
                k = prog[j]
                m = route[k]
                st = max(ready[j], avail[m])
                fin = st + proc[j, k]
                starts[(j, k)] = st
                avail[m] = fin
                ready[j] = fin
                prog[j] += 1
                cmax = max(cmax, fin)
            return cmax, starts

        def dispatch(rule, rng=None):
            prog = [0] * J
            ready = [0.0] * J
            avail = [0.0] * M
            order = []
            for _ in range(J * K):
                cand = []
                for j in range(J):
                    if prog[j] >= K:
                        continue
                    k = prog[j]
                    m = route[k]
                    st = max(ready[j], avail[m])
                    if rule == "layer":
                        key = (k, st)
                    elif rule == "mwkr":
                        key = (-chain[j, k], st)
                    elif rule == "fifo":
                        key = (ready[j], k)
                    else:
                        key = (st, k)
                    cand.append((key, j, st))
                cand.sort(key=lambda x: x[0])
                if rng is not None and len(cand) > 1:
                    _, j, st = cand[rng.randrange(min(3, len(cand)))]
                else:
                    _, j, st = cand[0]
                k = prog[j]
                fin = st + proc[j, k]
                order.append(j)
                avail[route[k]] = fin
                ready[j] = fin
                prog[j] += 1
            return order

        best_order, best_cmax = None, float("inf")
        for rule in ("layer", "mwkr", "fifo", "est"):
            o = dispatch(rule)
            c, _ = simulate(o)
            if c < best_cmax:
                best_cmax, best_order = c, o
        rng = random.Random(478)
        for _ in range(200 if J * K > 18 else 40):
            o = dispatch("layer", rng)
            c, _ = simulate(o)
            if c < best_cmax:
                best_cmax, best_order = c, o

        optimal = best_cmax <= lb + 1e-9
        nodes = 0
        if J * K <= 18 and not optimal:
            stack = [([0] * J, [0.0] * J, [0.0] * M, [])]
            capped = False
            while stack:
                prog, ready, avail, order = stack.pop()
                nodes += 1
                if nodes > 500000:
                    capped = True
                    break
                if len(order) == J * K:
                    c = max(ready)
                    if c < best_cmax - 1e-9:
                        best_cmax, best_order = c, list(order)
                    continue
                bound = 0.0
                for j in range(J):
                    if prog[j] < K:
                        bound = max(bound, ready[j] + chain[j, prog[j]])
                for m in range(M):
                    rem = sum(proc[j, k] for j in range(J)
                              for k in range(prog[j], K)
                              if route[k] == m)
                    if rem > 0:
                        bound = max(bound, avail[m] + rem)
                if bound >= best_cmax - 1e-9:
                    continue
                branches = []
                for j in range(J):
                    if prog[j] >= K:
                        continue
                    k = prog[j]
                    st = max(ready[j], avail[route[k]])
                    branches.append((st + proc[j, k], j))
                branches.sort(reverse=True)
                for _, j in branches:
                    k = prog[j]
                    st = max(ready[j], avail[route[k]])
                    fin = st + proc[j, k]
                    np_ = list(prog); np_[j] += 1
                    nr = list(ready); nr[j] = fin
                    na = list(avail); na[route[k]] = fin
                    stack.append((np_, nr, na, order + [j]))
            optimal = not capped

        cmax, starts = simulate(best_order)
        start_m = np.zeros((J, K))
        finish_m = np.zeros((J, K))
        for (j, k), st in starts.items():
            start_m[j, k] = st
            finish_m[j, k] = st + proc[j, k]
        fields = ["cmax", "start", "finish", "pattern", "machineLoad",
                  "lowerBound", "gap", "optimal", "nodes"]
        row = {
            "cmax": num(cmax),
            "start": start_m,
            "finish": finish_m,
            "pattern": np.array([m + 1 for m in route],
                                dtype=float).reshape(1, -1),
            "machineLoad": machine_load.reshape(1, -1),
            "lowerBound": num(lb),
            "gap": num(max(0.0, (cmax - lb) / cmax) if cmax > 0
                       else 0.0),
            "optimal": H["logical_scalar"](bool(optimal)),
            "nodes": num(nodes),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(cmax), info])

    return {"reentrant": (
        reentrant,
        "[cmax, info] = reentrant(P, layers)\n"
        "خط بازگشتی: P(j,m) زمان کار j روی ماشین m در هر لایه است و هر "
        "کار ماشین‌های ۱ تا M را به ترتیب، layers بار طی می‌کند "
        "(خط نیم‌رسانا و بازکاری). به جای layers می‌توان بردار الگوی "
        "ماشین‌ها داد و P را کار×عملیات گرفت. تا ۱۸ عملیات "
        "شاخه‌وکران دقیق و پس از آن دیسپچ با اولویت لایه و GRASP. "
        "info آغاز و پایان هر عملیات، الگو، بار ماشین‌ها، کران پایین "
        "و پرچم بهینگی را می‌دهد.\n"
        "مثال: [cmax, info] = reentrant([3 2; 2 4], 2)",
        (2, 2), "جعبه‌ابزار مهندسی صنایع")}
