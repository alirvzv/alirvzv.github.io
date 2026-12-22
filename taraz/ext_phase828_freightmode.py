"""Phase 828: freight mode choice by total logistics cost.
Each mode row is [fixedCost, ratePerTonKm, speedKmh, sigmaHours]
(sigma optional, default 0).  Total cost of a shipment is
transport + in-transit inventory holding + safety-stock holding
for lead-time variability (z = 1.65 service factor).  An optional
logit scale theta turns costs into choice shares.
"""
import math

_Z = 1.65
_HOURS_YEAR = 8760.0


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def freightmode(it, a):
        if not 5 <= len(a) <= 6:
            raise EvalError(
                "freightmode پنج یا شش ورودی می‌خواهد: "
                "[best, info] = freightmode(modes, distance, "
                "tons, value, holding [, theta])")
        try:
            modes = np.asarray(H["as_array"](a[0]), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError("freightmode: modes عددی است") \
                from None
        if modes.ndim != 2 or modes.shape[1] not in (3, 4) \
                or modes.shape[0] == 0:
            raise EvalError(
                "freightmode: modes ماتریسی است که هر سطرش یک "
                "شیوه با [هزینهٔ ثابت، نرخ هر تن-کیلومتر، سرعت "
                "km/h، انحراف معیار زمان ساعت] است")
        if not np.all(np.isfinite(modes)):
            raise EvalError(
                "freightmode: modes مقدار نامتناهی دارد")
        if np.any(modes[:, 0] < 0) or np.any(modes[:, 1] < 0) \
                or np.any(modes[:, 2] <= 0):
            raise EvalError(
                "freightmode: هزینه و نرخ نامنفی و سرعت مثبت است")
        sigma = modes[:, 3] if modes.shape[1] == 4 \
            else np.zeros(modes.shape[0])
        if np.any(sigma < 0):
            raise EvalError(
                "freightmode: انحراف معیار زمان نامنفی است")
        names = ("distance", "tons", "value", "holding")
        vals = []
        for name, v in zip(names, a[1:5]):
            try:
                vals.append(float(H["scalar"](v)))
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    f"freightmode: {name} عدد است") from None
        distance, tons, value, holding = vals
        if not all(np.isfinite(vals)) or distance <= 0 \
                or tons <= 0 or value < 0 or holding < 0:
            raise EvalError(
                "freightmode: distance و tons مثبت و value و "
                "holding نامنفی‌اند")
        transport = modes[:, 0] + modes[:, 1] * distance * tons
        transit_hours = distance / modes[:, 2]
        in_transit = (tons * value * holding * transit_hours
                      / _HOURS_YEAR)
        safety = (tons * value * holding * _Z * sigma
                  / _HOURS_YEAR)
        total = transport + in_transit + safety
        best = int(np.argmin(total)) + 1
        if len(a) == 6:
            try:
                theta = float(H["scalar"](a[5]))
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    "freightmode: theta مقیاس لاجیت است") from None
            if not np.isfinite(theta) or theta <= 0:
                raise EvalError("freightmode: theta عدد مثبت است")
            w = np.exp(-theta * (total - np.min(total)))
            shares = w / np.sum(w)
        else:
            shares = np.full(modes.shape[0], np.nan)
        fields = ["totalCost", "transportCost", "inTransitCost",
                  "safetyCost", "transitHours", "shares"]
        row = {
            "totalCost": np.array([total]),
            "transportCost": np.array([transport]),
            "inTransitCost": np.array([in_transit]),
            "safetyCost": np.array([safety]),
            "transitHours": np.array([transit_hours]),
            "shares": np.array([shares]),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [np.array([[float(best)]]),
                                   info])

    help_text = (
        "[best, info] = freightmode(modes, distance, tons, "
        "value, holding [, theta])\n"
        "انتخاب شیوهٔ حمل بار با هزینهٔ کل لجستیک: هر سطر modes "
        "یک شیوه است [هزینهٔ ثابت، نرخ هر تن-کیلومتر، سرعت "
        "کیلومتر بر ساعت، انحراف معیار زمان سفر ساعت (اختیاری)]؛ "
        "distance مسافت، tons وزن محموله، value ارزش هر تن بار و "
        "holding نرخ سالانهٔ نگهداری موجودی است. هزینهٔ کل هر "
        "شیوه = حمل + نگهداری موجودی در راه "
        "(tons*value*holding*زمان/8760) + نگهداری موجودی ایمنی "
        "برای نوسان زمان با ضریب خدمت ۱٫۶۵؛ شیوهٔ ارزان‌تر "
        "برنده است، پس بار گران و فوری شیوهٔ سریع و بار ارزان "
        "شیوهٔ کند را می‌برد. theta اختیاری هزینه‌ها را با "
        "لاجیت به سهم انتخاب بدل می‌کند. info ریز هزینه و زمان "
        "هر شیوه و سهم‌ها را می‌دهد.\n"
        "مثال: [best, info] = freightmode("
        "[500 0.05 60 4; 100 0.02 25 12], 800, 20, 5000, 0.25)")
    return {"freightmode": (freightmode, help_text, (-1, 2),
                            "جعبه‌ابزار مهندسی صنایع")}
