"""Phase 809: carbonfootprint and lca -- emissions accounting.

carbonfootprint(activity, factors, gwp): with a factor vector
(kgCO2e per unit) the footprint is activity .* factors; with a
factor matrix (kg of each gas per unit) and a GWP vector the
gases are weighted first and the per-gas totals are reported.

lca(A, demand, B, c): matrix life-cycle assessment.  A is the
technosphere matrix (production on the diagonal, inputs
negative), demand the functional unit, B the biosphere matrix
(emissions per unit process) and c the characterisation factors.
Scaling s solves A s = demand, inventory g = B s, impact c'g,
with per-process contributions (c'B) .* s.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def as_real(value, name):
        try:
            arr = np.asarray(H["as_array"](value), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(f"{name}: ورودی عددی است") from None
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise EvalError(f"{name}: ورودی ناتهی و متناهی است")
        return arr

    def carbonfootprint(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "carbonfootprint دو یا سه ورودی می‌خواهد: "
                "[perItem, info] = carbonfootprint(activity, "
                "factors, gwp)")
        activity = as_real(a[0], "carbonfootprint: activity")
        if min(activity.shape) != 1:
            raise EvalError("carbonfootprint: activity بردار "
                            "مقدار هر فعالیت است")
        activity = activity.ravel()
        factors = as_real(a[1], "carbonfootprint: factors")
        per_gas = np.zeros((1, 0))
        if factors.ndim == 2 and (min(factors.shape) > 1
                                  or len(a) == 3):
            if factors.shape[0] != len(activity):
                raise EvalError(
                    "carbonfootprint: ماتریس factors سطر به شمار "
                    "فعالیت‌ها دارد (kg هر گاز به ازای واحد)")
            if len(a) != 3:
                raise EvalError(
                    "carbonfootprint: با ماتریس گازها بردار gwp "
                    "لازم است")
            gwp = as_real(a[2], "carbonfootprint: gwp")
            if gwp.size != factors.shape[1] \
                    or min(gwp.shape) != 1:
                raise EvalError(
                    "carbonfootprint: gwp بردار هم‌طول شمار "
                    "گازهاست")
            gwp = gwp.ravel()
            per_unit = factors @ gwp
            per_gas = (activity @ factors).reshape(1, -1)
            mode = "gas-matrix"
        else:
            if factors.size != len(activity) \
                    or min(factors.shape) != 1:
                raise EvalError(
                    "carbonfootprint: factors بردار ضریب نشر "
                    "kgCO2e به ازای واحد، هم‌طول activity است")
            if len(a) == 3:
                raise EvalError(
                    "carbonfootprint: gwp فقط با ماتریس گازها "
                    "معنا دارد")
            per_unit = factors.ravel()
            mode = "co2e-factors"
        per_item = activity * per_unit
        total = float(per_item.sum())
        shares = per_item / total if total != 0 \
            else np.zeros_like(per_item)
        row = {
            "totalKg": num(total),
            "totalTonnes": num(total / 1000.0),
            "shares": shares.reshape(1, -1),
            "perGasKg": per_gas,
            "mode": mode,
        }
        info = StructArray(list(row.keys()), [[row]])
        return multi_out(it, [per_item.reshape(-1, 1), info])

    def lca(it, a):
        if len(a) != 4:
            raise EvalError(
                "lca چهار ورودی می‌خواهد: [impact, info] = "
                "lca(A, demand, B, c)")
        amat = as_real(a[0], "lca: A")
        demand = as_real(a[1], "lca: demand")
        bmat = as_real(a[2], "lca: B")
        cvec = as_real(a[3], "lca: c")
        if amat.ndim != 2 or amat.shape[0] != amat.shape[1]:
            raise EvalError("lca: A ماتریس مربعی فناوری است "
                            "(تولید روی قطر، نهاده منفی)")
        n = amat.shape[0]
        if n > 500:
            raise EvalError("lca: بیش از ۵۰۰ فرایند پذیرفته نیست")
        if demand.size != n or min(demand.shape) != 1:
            raise EvalError("lca: demand بردار واحد کارکردی "
                            "هم‌بعد با A است")
        demand = demand.ravel()
        if bmat.ndim == 1:
            bmat = bmat.reshape(1, -1)
        if bmat.ndim != 2 or bmat.shape[1] != n:
            raise EvalError("lca: B ماتریس زیست‌کره با ستون به "
                            "شمار فرایندهاست")
        if cvec.size != bmat.shape[0] or min(cvec.shape) != 1:
            raise EvalError("lca: c بردار عامل‌های مشخصه‌سازی "
                            "هم‌طول سطرهای B است")
        cvec = cvec.ravel()
        try:
            scaling = np.linalg.solve(amat, demand)
        except np.linalg.LinAlgError:
            raise EvalError("lca: ماتریس A تکین است؛ دستگاه "
                            "فرایندها حل‌پذیر نیست") from None
        inventory = bmat @ scaling
        impact = float(cvec @ inventory)
        contributions = (cvec @ bmat) * scaling
        row = {
            "scaling": scaling.reshape(1, -1),
            "inventory": inventory.reshape(1, -1),
            "contributions": contributions.reshape(1, -1),
            "negativeScaling": num(np.sum(scaling < -1e-12)),
        }
        info = StructArray(list(row.keys()), [[row]])
        return multi_out(it, [num(impact), info])

    return {
        "carbonfootprint": (
            carbonfootprint,
            "[perItem, info] = carbonfootprint(activity, "
            "factors, gwp)\n"
            "ردپای کربن فعالیت‌ها: activity مقدار هر فعالیت و "
            "factors یا بردار ضریب نشر kgCO2e به ازای واحد است، "
            "یا ماتریس kg هر گاز به ازای واحد که آنگاه gwp بردار "
            "پتانسیل گرمایش گازها لازم است و جمع هر گاز جدا "
            "گزارش می‌شود. perItem ردپای kgCO2e هر فعالیت (ستونی) "
            "و info جمع کل به kg و تن و سهم هر فعالیت را می‌دهد؛ "
            "فعالیت منفی (ترسیب) پذیرفته است.\n"
            "مثال: [perItem, info] = carbonfootprint([100 50], "
            "[0.5 2])",
            (-1, 2), "انرژی و محیط‌زیست"),
        "lca": (
            lca,
            "[impact, info] = lca(A, demand, B, c)\n"
            "ارزیابی چرخهٔ حیات ماتریسی: A ماتریس فناوری است "
            "(تولید روی قطر، نهاده‌ها منفی)، demand واحد کارکردی، "
            "B ماتریس زیست‌کره (نشر هر فرایند) و c عامل‌های "
            "مشخصه‌سازی. مقیاس فرایندها از A*s = demand، سیاهه از "
            "g = B*s و اثر از c'*g می‌آید؛ info مقیاس، سیاهه، سهم "
            "هر فرایند در اثر و شمار مقیاس‌های منفی را می‌دهد. A "
            "تکین خطاست.\n"
            "مثال: [impact, info] = lca([1 -0.5; 0 1], [0 10], "
            "[2 3], [1])",
            (-1, 2), "انرژی و محیط‌زیست"),
    }
