"""Phase 500: supplier selection and order allocation (TCO + MILP).

Each supplier row is [price, capacity, defectRate, leadDays,
fixedCost].  Effective unit cost adds quality and pipeline holding
to price: price + defectRate*defectCost + h*price*leadDays/365.
Allocating annual demand across suppliers with fixed costs for
opening a supplier is a mixed-integer program solved exactly with
HiGHS (scipy milp): continuous quantities, binary open/closed,
quantity <= capacity*open.  The cheapest-price supplier can lose
once defects and fixed costs are priced in, which is the point.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def procurement(it, a):
        if len(a) not in (3, 4):
            raise EvalError(
                "procurement سه یا چهار ورودی می‌خواهد: "
                "[alloc, cost, info] = procurement(demand, suppliers, "
                "defectCost, h)")
        try:
            sup = H["as_array"](a[1])
        except EvalError:
            raise EvalError("procurement: suppliers باید ماتریس عددی باشد")
        if isinstance(sup, str) or sup.dtype == object:
            raise EvalError("procurement: suppliers باید ماتریس عددی باشد")
        sup = np.asarray(sup, dtype=float)
        if sup.ndim != 2 or sup.shape[1] != 5 or sup.shape[0] == 0:
            raise EvalError(
                "procurement: هر سطر suppliers پنج ستون دارد: قیمت، "
                "ظرفیت، نرخ عیب، زمان تأمین روز و هزینهٔ ثابت گشایش")
        if not np.all(np.isfinite(sup)):
            raise EvalError("procurement: درایه‌های suppliers متناهی‌اند")
        price, capacity, defect, lead, fixed = (sup[:, j]
                                                 for j in range(5))
        if np.any(price < 0) or np.any(capacity < 0) or np.any(fixed < 0):
            raise EvalError(
                "procurement: قیمت و ظرفیت و هزینهٔ ثابت نامنفی‌اند")
        if np.any(defect < 0) or np.any(defect > 1):
            raise EvalError("procurement: نرخ عیب میان 0 و 1 است")
        if np.any(lead < 0):
            raise EvalError("procurement: زمان تأمین نامنفی است")
        try:
            demand = float(H["scalar"](a[0]))
            defect_cost = float(H["scalar"](a[2]))
            h = float(H["scalar"](a[3])) if len(a) == 4 else 0.0
        except EvalError:
            raise EvalError(
                "procurement: demand و defectCost و h اسکالرند") from None
        if not all(math.isfinite(v) for v in (demand, defect_cost, h)):
            raise EvalError("procurement: ورودی‌ها متناهی‌اند")
        if demand < 0 or defect_cost < 0 or h < 0:
            raise EvalError(
                "procurement: demand و defectCost و h نامنفی‌اند")
        if capacity.sum() < demand - 1e-9:
            raise EvalError(
                "procurement: مجموع ظرفیت تأمین‌کنندگان از تقاضا کمتر "
                "است")

        eff = price + defect * defect_cost + h * price * lead / 365.0
        n = sup.shape[0]
        from scipy.optimize import milp, LinearConstraint, Bounds
        # Variables [x(1..n), y(1..n)].
        c = np.concatenate([eff, fixed])
        integrality = np.concatenate([np.zeros(n), np.ones(n)])
        bounds = Bounds(np.zeros(2 * n),
                        np.concatenate([capacity, np.ones(n)]))
        # sum x = demand; x_i - capacity_i*y_i <= 0.
        a_eq = np.concatenate([np.ones(n), np.zeros(n)]).reshape(1, -1)
        a_link = np.hstack([np.eye(n), -np.diag(capacity)])
        constraints = [
            LinearConstraint(a_eq, demand, demand),
            LinearConstraint(a_link, -np.inf, np.zeros(n)),
        ]
        res = milp(c, integrality=integrality, bounds=bounds,
                   constraints=constraints)
        if not res.success:
            raise EvalError(
                "procurement: بهینه‌سازی انتخاب تأمین‌کننده ناموفق بود")
        alloc = np.maximum(res.x[:n], 0.0)
        opened = res.x[n:] > 0.5
        cost = float(eff @ alloc + fixed @ opened)
        info = H["StructArray"](
            ["effectiveUnitCost", "selected", "avgPrice", "expDefects",
             "weightedLeadDays", "fixedCostTotal", "variableCostTotal"],
            [[{"effectiveUnitCost": eff.reshape(1, -1),
               "selected": opened.astype(float).reshape(1, -1),
               "avgPrice": np.array([[
                   float(price @ alloc) / demand if demand > 0 else 0.0]]),
               "expDefects": np.array([[float(defect @ alloc)]]),
               "weightedLeadDays": np.array([[
                   float(lead @ alloc) / demand if demand > 0 else 0.0]]),
               "fixedCostTotal": np.array([[float(fixed @ opened)]]),
               "variableCostTotal": np.array([[float(eff @ alloc)]])}]])
        return H["multi_out"](it, [alloc.reshape(1, -1),
                                   np.array([[cost]]), info])

    help_text = (
        "[alloc, cost, info] = procurement(demand, suppliers, "
        "defectCost, h)\n"
        "تدارکات و انتخاب تأمین‌کننده با هزینهٔ کل مالکیت: هر سطر "
        "suppliers یک تأمین‌کننده است با ستون‌های قیمت، ظرفیت، نرخ عیب، "
        "زمان تأمین به روز و هزینهٔ ثابت گشایش. هزینهٔ مؤثر هر واحد "
        "قیمت به‌علاوهٔ نرخ عیب ضرب در defectCost به‌علاوهٔ نگهداری در "
        "راه h*price*lead/365 است (h اختیاری، نرخ سالانه). تخصیص تقاضای "
        "سالانه demand با هزینهٔ ثابت گشایش یک برنامهٔ عدد صحیح آمیخته "
        "است و دقیق با HiGHS حل می‌شود، پس ارزان‌ترین قیمت می‌تواند پس "
        "از قیمت‌گذاری عیب و هزینهٔ ثابت ببازد. info هزینهٔ مؤثر هر "
        "تأمین‌کننده، برگزیده‌ها، قیمت میانگین، عیب مورد انتظار و زمان "
        "تأمین موزون را دارد. خروجی تکی همان alloc است.\n"
        "مثال: [alloc, cost, info] = procurement(1000, "
        "[10 600 0.01 7 500; 9 800 0.08 21 200], 50, 0.2)")
    return {"procurement": (procurement, help_text, (-1, 3),
                            "جعبه‌ابزار مهندسی صنایع")}
