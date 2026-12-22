"""Phase 480: shift workforce scheduling (workforce).

workforce(demand, lengths, costs): demand(t) workers must be on duty
in period t; a shift of type k starts in some period and covers
lengths(k) consecutive periods (clipped at the horizon end) at cost
costs(k) per worker.  Chooses integer shift starts of minimum total
cost meeting every period's demand -- the classic personnel
scheduling covering model, solved exactly as a mixed-integer program
(HiGHS via scipy.optimize.milp).  Coverage and surplus are recomputed
from the rounded solution before reporting.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"workforce: {what} باید عددی باشد") \
                from None
        if a.ndim != 2 or a.size == 0 or min(a.shape) != 1 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"workforce: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel()

    def workforce(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError("workforce دو یا سه ورودی می‌خواهد: "
                            "[cost, info] = workforce(demand, "
                            "lengths, costs)")
        demand = vec(a[0], "demand")
        lengths = vec(a[1], "lengths")
        costs = vec(a[2], "costs") if len(a) == 3 \
            else np.ones_like(lengths)
        T, K = len(demand), len(lengths)
        if len(costs) != K:
            raise EvalError("workforce: costs هم‌اندازهٔ lengths است")
        if np.any(demand < 0) or np.any(demand != np.round(demand)):
            raise EvalError("workforce: تقاضا عدد صحیح نامنفی است")
        if np.any(lengths < 1) or np.any(lengths != np.round(lengths)):
            raise EvalError("workforce: طول شیفت عدد صحیح مثبت است")
        if np.any(costs < 0):
            raise EvalError("workforce: هزینهٔ شیفت نامنفی است")
        if T * K > 5000:
            raise EvalError("workforce: حداکثر 5000 متغیر شروع شیفت "
                            "پشتیبانی می‌شود")
        lengths = lengths.astype(int)

        from scipy.optimize import milp, LinearConstraint, Bounds
        from scipy import sparse
        # Variable x[t*K+k]: workers starting period t on shift k.
        rows, cols, vals = [], [], []
        for t in range(T):
            for k in range(K):
                for u in range(t, min(T, t + lengths[k])):
                    rows.append(u)
                    cols.append(t * K + k)
                    vals.append(1.0)
        A = sparse.coo_matrix((vals, (rows, cols)),
                              shape=(T, T * K)).tocsc()
        c = np.tile(costs, T)
        res = milp(c, integrality=np.ones(T * K),
                   bounds=Bounds(0, np.inf),
                   constraints=LinearConstraint(A, demand, np.inf),
                   options={"time_limit": 60, "mip_rel_gap": 0.0})
        feasible = res.x is not None
        if feasible:
            starts = np.round(res.x).reshape(T, K)
            coverage = np.zeros(T)
            for t in range(T):
                for k in range(K):
                    coverage[t:min(T, t + lengths[k])] += starts[t, k]
            cost = float(np.sum(starts * costs[None, :]))
            violations = int(np.sum(coverage < demand - 1e-9))
        else:
            starts = np.zeros((T, K))
            coverage = np.zeros(T)
            cost = float("inf")
            violations = int(np.sum(demand > 0))
        fields = ["cost", "starts", "coverage", "surplus",
                  "totalWorkers", "feasible", "optimal", "violations"]
        row = {
            "cost": num(cost),
            "starts": starts,
            "coverage": coverage.reshape(1, -1),
            "surplus": (coverage - demand).reshape(1, -1),
            "totalWorkers": num(starts.sum()),
            "feasible": H["logical_scalar"](bool(feasible)),
            "optimal": H["logical_scalar"](
                bool(feasible and res.status == 0)),
            "violations": num(violations),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(cost), info])

    return {"workforce": (
        workforce,
        "[cost, info] = workforce(demand, lengths, costs)\n"
        "برنامه‌ریزی نیروی انسانی شیفتی: demand(t) شمار نیروی لازم در "
        "دورهٔ t است و شیفت نوع k از هر دوره‌ای آغاز شود lengths(k) "
        "دورهٔ پیاپی را با هزینهٔ costs(k) برای هر نیرو پوشش می‌دهد. "
        "شمار صحیح شروع هر شیفت با کمینهٔ هزینه چنان برگزیده می‌شود که "
        "تقاضای همهٔ دوره‌ها برآورده شود (مدل پوششی کلاسیک، حل دقیق "
        "با برنامه‌ریزی عدد صحیح). info شروع‌ها، پوشش و مازاد هر دوره، "
        "کل نیرو و پرچم‌های شدنی و بهینگی را می‌دهد.\n"
        "مثال: [cost, info] = workforce([2 3 3 2], [2 3], [1 1.4])",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
