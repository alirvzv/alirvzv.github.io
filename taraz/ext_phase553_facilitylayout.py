"""Phase 553: facilitylayout -- CRAFT pairwise-exchange layout.

Departments assigned to locations; cost = sum over i<j of
flow(i,j) * distance(loc_i, loc_j).  CRAFT improvement: repeatedly
take the best pairwise location exchange (fixed departments never
move) until no exchange lowers the cost.  Flow is symmetrised as
F + F' over 2 pairs counted once, i.e. pair weight F(i,j)+F(j,i)
halved only if the caller already symmetrised -- see help: the
pair weight used is F(i,j) + F(j,i) for i<j, so a symmetric F
counts each direction once in total.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what):
        a = H["as_array"](v) if not isinstance(v, str) else None
        if a is None or not isinstance(a, np.ndarray) \
                or np.iscomplexobj(a) or a.size == 0 or a.ndim != 2:
            raise EvalError(
                f"facilitylayout: {what} باید ماتریس حقیقی باشد")
        x = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(x)):
            raise EvalError(f"facilitylayout: {what} باید متناهی باشد")
        return x

    def facilitylayout(it, a):
        if len(a) not in (3, 4):
            raise EvalError(
                "facilitylayout سه یا چهار ورودی می‌خواهد: "
                "[assign, info] = facilitylayout(flow, dist, assign0, "
                "fixed)")
        flow = mat(a[0], "جریان میان بخش‌ها")
        dist = mat(a[1], "فاصلهٔ مکان‌ها")
        assign0 = mat(a[2], "تخصیص آغازین").ravel()
        n = flow.shape[0]
        if flow.shape != (n, n) or dist.shape != (n, n):
            raise EvalError(
                "facilitylayout: flow و dist هر دو مربعی و هم‌اندازه‌اند")
        if len(assign0) != n or np.any(assign0 != np.floor(assign0)) \
                or sorted(assign0.astype(int)) != list(range(1, n + 1)):
            raise EvalError(
                "facilitylayout: assign0 جایگشتی از 1 تا n است "
                "(مکان هر بخش)")
        if np.any(flow < 0) or np.any(dist < 0):
            raise EvalError(
                "facilitylayout: جریان و فاصله منفی نمی‌شوند")
        fixed = mat(a[3], "بخش‌های ثابت").ravel() if len(a) == 4 \
            else np.zeros(n)
        if len(fixed) != n or np.any((fixed != 0) & (fixed != 1)):
            raise EvalError(
                "facilitylayout: fixed بردار صفر و یک هم‌طول بخش‌هاست")

        weight = flow + flow.T  # pair weight, counted once for i<j

        def cost(assign):
            loc = assign.astype(int) - 1
            total = 0.0
            for i in range(n):
                for j in range(i + 1, n):
                    total += weight[i, j] * dist[loc[i], loc[j]]
            return total

        assign = assign0.copy()
        history = [cost(assign)]
        swaps = 0
        improved = True
        while improved:
            improved = False
            best = None
            for i in range(n):
                if fixed[i]:
                    continue
                for j in range(i + 1, n):
                    if fixed[j]:
                        continue
                    trial = assign.copy()
                    trial[i], trial[j] = assign[j], assign[i]
                    c = cost(trial)
                    if c < history[-1] - 1e-12 and \
                            (best is None or c < best[0]):
                        best = (c, trial)
            if best is not None:
                assign = best[1]
                history.append(best[0])
                swaps += 1
                improved = True

        fields = ["initialCost", "finalCost", "improvementPct",
                  "swaps", "costHistory"]
        row = {
            "initialCost": num(history[0]),
            "finalCost": num(history[-1]),
            "improvementPct": num(
                100.0 * (history[0] - history[-1]) / history[0]
                if history[0] > 0 else 0.0),
            "swaps": num(swaps),
            "costHistory": np.array(history).reshape(1, -1),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [assign.reshape(1, -1), info])

    return {"facilitylayout": (
        facilitylayout,
        "[assign, info] = facilitylayout(flow, dist, assign0, fixed)\n"
        "چیدمان تسهیلات با CRAFT: هزینه = مجموع روی جفت‌بخش‌ها از "
        "وزن جریان ضربدر فاصلهٔ مکان‌هایشان، که وزن جفت (i,j) برابر "
        "flow(i,j)+flow(j,i) است؛ پس flow متقارن هر جهت را یک بار "
        "می‌شمارد. از assign0 (مکان هر بخش، جایگشت 1 تا n) با بهترین "
        "جابه‌جایی جفتی پی‌درپی تا نبود بهبود پیش می‌رود و بخش‌های "
        "fixed=1 نمی‌جنبند. info هزینهٔ آغاز و پایان، درصد بهبود، "
        "شمار جابه‌جایی و تاریخچهٔ هزینه را می‌دهد.\n"
        "مثال: F = [0 10 1; 10 0 10; 1 10 0]; D = [0 1 2; 1 0 1; "
        "2 1 0]; [assign, info] = facilitylayout(F, D, [1 3 2])",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
