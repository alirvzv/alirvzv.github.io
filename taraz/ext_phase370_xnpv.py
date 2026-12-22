"""Phase 370: XNPV, MIRR and payback (irr/xirr exist, 243).

xnpv(rate, amounts, dates) discounts irregular cash flows to the
first date (actual/365). mirr(cfs, financeRate, reinvestRate) is the
modified IRR for equally spaced flows. payback(cfs, rate) is the
interpolated period at which cumulative (discounted) flow turns
non-negative, NaN if it never does.
"""
import math
from datetime import date


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def vec(a, name, what):
        try:
            x = np.asarray(H["as_array"](a), dtype=float)
        except Exception:
            raise EvalError(f"{name}: {what} باید بردار عددی باشد") \
                from None
        if x.ndim != 2 or min(x.shape) != 1 or x.size == 0 \
                or not np.all(np.isfinite(x)):
            raise EvalError(f"{name}: {what} بردار عددی ناتهی و متناهی است")
        return x.ravel()

    def scalar(a, name, what):
        try:
            v = float(H["scalar"](a))
        except EvalError:
            raise EvalError(f"{name}: {what} باید اسکالر باشد") from None
        if not math.isfinite(v):
            raise EvalError(f"{name}: {what} باید متناهی باشد")
        return v

    def dates(a, name):
        if isinstance(a, H["CellArray"]):
            out = []
            for row in a.data:
                for c in row:
                    t = H["text_of"](c)
                    if t is None:
                        raise EvalError(f"{name}: تاریخ‌ها رشتهٔ "
                                        "'yyyy-mm-dd' یا datenum‌اند")
                    try:
                        y, m, d = (int(p) for p in t.strip().split("-"))
                        out.append(date(y, m, d).toordinal())
                    except ValueError:
                        raise EvalError(f"{name}: تاریخ '{t}' باید "
                                        "'yyyy-mm-dd' باشد") from None
            return np.array(out, dtype=float)
        return vec(a, name, "dates")  # datenum differences are days

    def xnpv(it, a):
        if len(a) != 3:
            raise EvalError("xnpv سه ورودی می‌خواهد: "
                            "v = xnpv(rate, amounts, dates)")
        rate = scalar(a[0], "xnpv", "نرخ تنزیل")
        if rate <= -1:
            raise EvalError("xnpv: نرخ تنزیل از ‎-1‎ بزرگ‌تر است")
        amounts = vec(a[1], "xnpv", "amounts")
        ds = dates(a[2], "xnpv")
        if len(amounts) != len(ds):
            raise EvalError("xnpv: amounts و dates هم‌طول‌اند")
        years = (ds - ds[0]) / 365.0
        return np.array([[float(np.sum(amounts
                                        / (1 + rate) ** years))]])

    def mirr(it, a):
        if len(a) != 3:
            raise EvalError("mirr سه ورودی می‌خواهد: "
                            "r = mirr(cfs, financeRate, reinvestRate)")
        cfs = vec(a[0], "mirr", "cfs")
        fin = scalar(a[1], "mirr", "نرخ تأمین مالی")
        rein = scalar(a[2], "mirr", "نرخ سرمایه‌گذاری مجدد")
        if fin <= -1 or rein <= -1:
            raise EvalError("mirr: نرخ‌ها از ‎-1‎ بزرگ‌ترند")
        if len(cfs) < 2:
            raise EvalError("mirr: دست‌کم دو جریان نقدی لازم است")
        pos, neg = cfs > 0, cfs < 0
        if not pos.any() or not neg.any():
            raise EvalError("mirr: جریان مثبت و منفی هر دو لازم است")
        t = np.arange(len(cfs))
        fv = np.sum(cfs[pos] * (1 + rein) ** (len(cfs) - 1 - t[pos]))
        pv = np.sum(cfs[neg] / (1 + fin) ** t[neg])
        return np.array([[float((fv / abs(pv))
                                 ** (1.0 / (len(cfs) - 1)) - 1)]])

    def payback(it, a):
        if len(a) not in (1, 2):
            raise EvalError("payback یک یا دو ورودی می‌خواهد: "
                            "p = payback(cfs, rate)")
        cfs = vec(a[0], "payback", "cfs")
        rate = scalar(a[1], "payback", "نرخ تنزیل") if len(a) == 2 else 0.0
        if rate <= -1:
            raise EvalError("payback: نرخ تنزیل از ‎-1‎ بزرگ‌تر است")
        disc = cfs / (1 + rate) ** np.arange(len(cfs))
        cum = np.cumsum(disc)
        if cum[0] >= 0:
            return np.array([[0.0]])
        for i in range(1, len(cfs)):
            if cum[i] >= 0:
                frac = -cum[i - 1] / disc[i] if disc[i] != 0 else 0.0
                return np.array([[float(i - 1 + frac)]])
        return np.array([[np.nan]])

    cat = "مالی و اقتصادسنجی"
    return {
        "xnpv": (xnpv,
                 "v = xnpv(rate, amounts, dates)\n"
                 "ارزش فعلی جریان‌های نقدی با تاریخ‌های نامنظم، تنزیل‌شده "
                 "به تاریخ نخست (واقعی/365)؛ dates سلول رشته‌های "
                 "'yyyy-mm-dd' یا بردار datenum است. با xirr جفت است: "
                 "xnpv(xirr(...), ...) صفر می‌شود.\n"
                 "مثال: v = xnpv(0.1, [-1000 1100], {'2024-01-01','2025-01-01'})",
                 (3, 1), cat),
        "mirr": (mirr,
                 "r = mirr(cfs, financeRate, reinvestRate)\n"
                 "نرخ بازده داخلی تعدیل‌شده: جریان‌های منفی با نرخ تأمین "
                 "مالی تنزیل و مثبت‌ها با نرخ سرمایه‌گذاری مجدد تا پایان "
                 "انباشته می‌شوند؛ cfs از دورهٔ صفر آغاز می‌شود.\n"
                 "مثال: r = mirr([-1000 300 400 500], 0.1, 0.12)",
                 (3, 1), cat),
        "payback": (payback,
                    "p = payback(cfs, rate)\n"
                    "دورهٔ بازگشت سرمایه با درون‌یابی خطی در دورهٔ واپسین؛ "
                    "با rate تنزیل‌شده است (پیش‌فرض صفر) و اگر سرمایه "
                    "برنگردد NaN برمی‌گردد.\n"
                    "مثال: p = payback([-100 40 40 40])",
                    (-1, 1), cat),
    }
