"""Phase 776: bondduration -- duration/convexity of arbitrary
cash flows.

bondprice handles the standard coupon bond; bondduration takes any
dated cash-flow schedule (times in years, amounts) and a yield with
compounding frequency freq, and returns price, Macaulay and
modified duration, convexity, DV01 and the key-rate (per-cash-flow)
duration contributions, which sum to the modified duration.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vector(v, name):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                f"bondduration: {name} بردار عددی است") from None
        if arr.size == 0 or min(arr.shape) != 1:
            raise EvalError(f"bondduration: {name} بردار ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"bondduration: {name} متناهی است")
        return arr.ravel()

    def scalar(v, name):
        try:
            x = float(H["scalar"](v))
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                f"bondduration: {name} اسکالر عددی است") from None
        if not math.isfinite(x):
            raise EvalError(f"bondduration: {name} متناهی است")
        return x

    def bondduration(it, a):
        if len(a) not in (3, 4):
            raise EvalError(
                "bondduration سه یا چهار ورودی می‌خواهد: [price, "
                "info] = bondduration(times, cashflows, yieldRate, "
                "freq)")
        times = vector(a[0], "times زمان جریان‌ها (سال)")
        flows = vector(a[1], "cashflows مبالغ جریان‌ها")
        y = scalar(a[2], "yieldRate بازده تا سررسید")
        freq = scalar(a[3], "freq پرداخت در سال") \
            if len(a) == 4 else 1.0
        if times.shape != flows.shape:
            raise EvalError(
                "bondduration: times و cashflows هم‌طول‌اند")
        if np.any(times <= 0):
            raise EvalError("bondduration: times مثبت است (سال)")
        if freq != int(freq) or not 1 <= freq <= 365:
            raise EvalError(
                "bondduration: freq عدد صحیح میان ۱ و ۳۶۵ است")
        freq = int(freq)
        if y <= -freq:
            raise EvalError(
                "bondduration: yieldRate باید از ‎-freq بزرگ‌تر "
                "باشد")
        base = 1.0 + y / freq
        pv = flows / base ** (freq * times)
        price = float(pv.sum())
        if price == 0.0:
            raise EvalError(
                "bondduration: قیمت صفر است؛ دیرش تعریف نمی‌شود")
        macaulay = float((times * pv).sum() / price)
        modified = macaulay / base
        convexity = float(
            (pv * times * (times + 1.0 / freq)).sum()
            / (price * base ** 2))
        key_rate = pv * times / (base * price)
        fields = ["macaulayDuration", "modifiedDuration",
                  "convexity", "dv01", "keyRateDurations",
                  "presentValues", "yieldRate", "freq"]
        row = {
            "macaulayDuration": num(macaulay),
            "modifiedDuration": num(modified),
            "convexity": num(convexity),
            "dv01": num(modified * price * 1e-4),
            "keyRateDurations": key_rate.reshape(1, -1),
            "presentValues": pv.reshape(1, -1),
            "yieldRate": num(y), "freq": num(freq),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(price), info])

    return {
        "bondduration": (
            bondduration,
            "[price, info] = bondduration(times, cashflows, "
            "yieldRate, freq)\n"
            "قیمت و دیرش و تحدب هر برنامهٔ جریان نقدی دلخواه: "
            "times زمان‌ها به سال و cashflows مبالغ‌اند و تنزیل با "
            "بازده yieldRate و ترکیب freq بار در سال (پیش‌فرض ۱) "
            "انجام می‌شود. info دیرش مکالی، دیرش تعدیل‌شده، تحدب، "
            "DV01 (تغییر قیمت به ازای یک نقطهٔ پایه)، سهم دیرش هر "
            "جریان keyRateDurations که جمعشان دیرش تعدیل‌شده است و "
            "ارزش فعلی هر جریان را می‌دهد.\n"
            "مثال: [price, info] = bondduration([1 2 3 4 5], "
            "[5 5 5 5 105], 0.06)",
            (-1, 2), "مالی و اقتصادسنجی"),
    }
