"""Phase 869: taxi fare and joint cost allocation.

taxishare: the airport/taxi problem.  costs(i) is what passenger
i would pay alone (fare to their stop).  The Shapley allocation
of the airport game splits each cost segment equally among the
passengers still on board: sort the costs, each increment
c_(k) - c_(k-1) is shared by the n-k+1 passengers riding that
segment.  Equal split and proportional split are reported for
comparison; only the Shapley split is in the core.

jointcost: a general cost game c(S) for all coalitions (vector
length 2^n, bitmask + 1, c(empty) = 0).  Shapley cost shares,
with the core slack min_S c(S) - sum_{i in S} phi_i: nonnegative
exactly when no coalition can do better by leaving.
"""
import math
from math import factorial


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vector(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"{name}: بردار عددی است، نه رشته")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"{name}: ورودی مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(f"{name}: بردار ناتهی است")
        arr = arr.ravel()
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"{name}: همهٔ خانه‌ها متناهی‌اند")
        return arr

    def taxishare(it, a):
        if len(a) != 1:
            raise EvalError(
                "taxishare یک ورودی می‌خواهد: "
                "[shares, info] = taxishare(costs)")
        costs = vector(a[0], "taxishare")
        if costs.size > 100000:
            raise EvalError("taxishare: مسافران بیش از اندازه‌اند")
        if np.any(costs < 0):
            raise EvalError("taxishare: کرایه‌ها نامنفی‌اند")
        n = costs.size
        total = float(costs.max()) if n else 0.0
        order = sorted(range(n), key=lambda i: (costs[i], i))
        shares = np.zeros(n)
        previous = 0.0
        for rank, i in enumerate(order):
            increment = costs[i] - previous
            riding = n - rank
            for j in order[rank:]:
                shares[j] += increment / riding
            previous = costs[i]
        equal = np.full(n, total / n)
        proportional = (total * costs / costs.sum()
                        if costs.sum() > 0 else np.zeros(n))
        fields = ["totalFare", "equalSplit", "proportionalSplit",
                  "standalone", "savings"]
        row = {
            "totalFare": num(total),
            "equalSplit": np.array([equal]),
            "proportionalSplit": np.array([proportional]),
            "standalone": np.array([costs]),
            "savings": np.array([costs - shares]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [np.array([shares]), info])

    def jointcost(it, a):
        if len(a) != 1:
            raise EvalError(
                "jointcost یک ورودی می‌خواهد: "
                "[shares, info] = jointcost(c)")
        c = vector(a[0], "jointcost")
        if c.size < 2:
            raise EvalError(
                "jointcost: c برداری با طول 2^n و n دست‌کم ۱ است")
        n = int(round(math.log2(c.size)))
        if (1 << n) != c.size:
            raise EvalError(
                "jointcost: طول c باید توان ۲ باشد (هزینهٔ همهٔ ائتلاف‌ها)")
        if n > 12:
            raise EvalError(
                "jointcost: شمار طرف‌ها حداکثر ۱۲ است (محاسبهٔ دقیق)")
        if abs(c[0]) > 1e-9 * max(1.0, abs(c[-1])):
            raise EvalError(
                "jointcost: هزینهٔ ائتلاف تهی c(1) باید صفر باشد")
        popcount = [bin(s).count("1") for s in range(1 << n)]
        weight = [factorial(k) * factorial(n - k - 1) / factorial(n)
                  for k in range(n)]
        shares = np.zeros(n)
        for i in range(n):
            bit = 1 << i
            total = 0.0
            for s in range(1 << n):
                if s & bit:
                    continue
                total += weight[popcount[s]] * (c[s | bit] - c[s])
            shares[i] = total
        min_slack = math.inf
        for s in range(1, 1 << n):
            paid = sum(shares[i] for i in range(n) if s & (1 << i))
            min_slack = min(min_slack, c[s] - paid)
        standalone = np.array([c[1 << i] for i in range(n)])
        fields = ["n", "totalCost", "coreMinSlack", "inCore",
                  "standalone", "savings"]
        row = {
            "n": num(n),
            "totalCost": num(c[-1]),
            "coreMinSlack": num(min_slack),
            "inCore": num(1 if min_slack >= -1e-9 else 0),
            "standalone": np.array([standalone]),
            "savings": np.array([standalone - shares]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [np.array([shares]), info])

    return {
        "taxishare": (
            taxishare,
            "[shares, info] = taxishare(costs)\n"
            "تخصیص کرایهٔ تاکسی (مسئلهٔ فرودگاه): costs(i) کرایه‌ای "
            "است که مسافر i تنها می‌پرداخت. سهم شپلی هر پارهٔ مسیر "
            "را میان مسافران حاضر در آن پاره برابر تقسیم می‌کند: "
            "کرایه‌ها مرتب می‌شوند و افزایش هر پله میان مسافران "
            "باقی‌مانده سرشکن می‌شود؛ جمع سهم‌ها کرایهٔ کل (بیشینهٔ "
            "costs) است و هیچ ائتلافی از جدا شدن سود نمی‌برد. info "
            "کرایهٔ کل، تقسیم برابر، تقسیم متناسب و صرفه‌جویی هر "
            "مسافر نسبت به سفر تنها را برای مقایسه می‌دهد.\n"
            "مثال: [shares, info] = taxishare([10 20 30])",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
        "jointcost": (
            jointcost,
            "[shares, info] = jointcost(c)\n"
            "تخصیص هزینهٔ مشترک با مقدار شپلی: c هزینهٔ همهٔ "
            "ائتلاف‌هاست، برداری با طول 2^n که خانهٔ mask+1 هزینهٔ "
            "ائتلافی است که بیت i-1 ماسکش عضویت طرف i را نشان "
            "می‌دهد و c(1) صفر است؛ حداکثر ۱۲ طرف. shares سهم هر "
            "طرف از هزینهٔ کل است. info کمینهٔ شلختگی هسته را "
            "می‌دهد: نامنفی یعنی هیچ ائتلافی با جدا شدن کمتر "
            "نمی‌پردازد، و صرفه‌جویی هر طرف نسبت به هزینهٔ تنهایش "
            "را هم می‌دهد.\n"
            "مثال: [shares, info] = jointcost([0 10 12 15])",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
