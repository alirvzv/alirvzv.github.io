"""Phase 818: multinomial-logit route choice.  Utility of route i
is U_i = asc_i - theta*cost_i; choice probabilities are the
softmax of U.  info carries the logsum (inclusive value), the
expected perceived cost -(logsum)/theta in cost units when asc=0,
the probability-weighted cost and the choice entropy.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def vec(name, v):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                f"logitroute: {name} باید عددی باشد") from None
        if a.size == 0 or min(a.shape) != 1:
            raise EvalError(f"logitroute: {name} بردار ناتهی است")
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"logitroute: {name} مقدار نامتناهی دارد")
        return a.ravel()

    def logitroute(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "logitroute دو یا سه ورودی می‌خواهد: "
                "[probs, info] = logitroute(costs, theta [, asc])")
        costs = vec("costs", a[0])
        try:
            theta = float(H["scalar"](a[1]))
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                "logitroute: theta حساسیت به هزینه است") from None
        if not np.isfinite(theta) or theta <= 0:
            raise EvalError("logitroute: theta عدد مثبت است")
        asc = np.zeros_like(costs)
        if len(a) == 3:
            asc = vec("asc", a[2])
            if asc.size != costs.size:
                raise EvalError(
                    "logitroute: asc هم‌اندازهٔ costs است، یک "
                    "ثابت خاص هر مسیر")
        util = asc - theta * costs
        shift = float(np.max(util))
        w = np.exp(util - shift)
        probs = w / np.sum(w)
        logsum = shift + math.log(float(np.sum(w)))
        entropy = -float(np.sum(probs * np.log(
            np.maximum(probs, 1e-300))))
        fields = ["utility", "logsum", "expectedCost",
                  "perceivedCost", "entropy", "bestRoute"]
        row = {
            "utility": np.array([util]),
            "logsum": np.array([[logsum]]),
            "expectedCost": np.array(
                [[float(np.sum(probs * costs))]]),
            "perceivedCost": np.array([[-logsum / theta]]),
            "entropy": np.array([[entropy]]),
            "bestRoute": np.array(
                [[float(int(np.argmax(probs)) + 1)]]),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [np.array([probs]), info])

    help_text = (
        "[probs, info] = logitroute(costs, theta [, asc])\n"
        "انتخاب مسیر با لاجیت چندجمله‌ای: مطلوبیت مسیر i برابر "
        "asc(i)-theta*costs(i) است و probs(i) سهم انتخاب آن مسیر "
        "از میان همهٔ مسیرهاست؛ theta>0 حساسیت به هزینه است "
        "(theta بزرگ یعنی انتخاب تقریباً قطعیِ ارزان‌ترین مسیر، "
        "theta کوچک یعنی سهم‌های نزدیک به هم) و asc ثابت خاص هر "
        "مسیر است (پیش‌فرض صفر) که جذابیت غیرهزینه‌ای مسیر را "
        "می‌گیرد. info مطلوبیت‌ها، لگ‌سام (ارزش فراگیر)، هزینهٔ "
        "مورد انتظار sum(probs.*costs)، هزینهٔ ادراک‌شده "
        "-logsum/theta، آنتروپی انتخاب و شمارهٔ محتمل‌ترین مسیر "
        "را می‌دهد.\n"
        "مثال: [probs, info] = logitroute([10 12 15], 0.5)")
    return {"logitroute": (logitroute, help_text, (-1, 2),
                           "جعبه‌ابزار مهندسی صنایع")}
