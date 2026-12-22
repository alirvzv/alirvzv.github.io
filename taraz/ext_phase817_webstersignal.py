"""Phase 817: Webster optimum signal timing.  For critical lane
flows q_i and saturation flows s_i, y_i = q_i/s_i, Y = sum y_i,
optimum cycle C0 = (1.5L+5)/(1-Y) with total lost time L, greens
split in proportion to y_i.  Delay per phase is Webster's
uniform + random terms (the empirical correction is omitted).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def vec(name, v):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                f"webstersignal: {name} باید عددی باشد") from None
        if a.size == 0 or min(a.shape) != 1:
            raise EvalError(
                f"webstersignal: {name} بردار ناتهی است")
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"webstersignal: {name} مقدار نامتناهی دارد")
        return a.ravel()

    def webstersignal(it, a):
        if not 3 <= len(a) <= 4:
            raise EvalError(
                "webstersignal سه یا چهار ورودی می‌خواهد: "
                "[cycle, greens, info] = webstersignal(q, s, L "
                "[, cycle])")
        q = vec("q", a[0])
        s = vec("s", a[1])
        if q.size != s.size:
            raise EvalError(
                "webstersignal: q و s هم‌اندازه‌اند، یک مؤلفه "
                "برای هر فاز")
        if np.any(q < 0) or np.any(s <= 0):
            raise EvalError(
                "webstersignal: جریان نامنفی و جریان اشباع "
                "مثبت است")
        try:
            lost = float(H["scalar"](a[2]))
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                "webstersignal: L زمان تلف‌شدهٔ کل چرخه است") \
                from None
        if not np.isfinite(lost) or lost < 0:
            raise EvalError(
                "webstersignal: L عدد نامنفی است (ثانیه)")
        y = q / s
        big_y = float(np.sum(y))
        if big_y >= 1.0:
            raise EvalError(
                "webstersignal: مجموع نسبت‌های جریان Y به ۱ "
                "رسیده یا از آن گذشته است؛ تقاطع فوق‌اشباع است "
                "و فرمول وبستر کاربرد ندارد")
        if big_y == 0.0:
            raise EvalError(
                "webstersignal: همهٔ جریان‌ها صفرند؛ زمان‌بندی "
                "معنا ندارد")
        c_opt = (1.5 * lost + 5.0) / (1.0 - big_y)
        if len(a) == 4:
            try:
                cycle = float(H["scalar"](a[3]))
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    "webstersignal: cycle طول چرخه است") from None
            if not np.isfinite(cycle) or cycle <= lost:
                raise EvalError(
                    "webstersignal: cycle باید از L بزرگ‌تر باشد")
        else:
            cycle = c_opt
        greens = (cycle - lost) * y / big_y
        lam = greens / cycle
        capacity = s * lam
        x = np.where(capacity > 0, q / np.maximum(capacity, 1e-300),
                     0.0)
        # Webster delay: uniform + random terms, q in veh/s.
        qs = q / 3600.0
        delay = np.zeros_like(q)
        for i in range(q.size):
            if q[i] == 0:
                continue
            if x[i] >= 1.0:
                delay[i] = np.inf
                continue
            uniform = (cycle * (1.0 - lam[i]) ** 2
                       / (2.0 * (1.0 - lam[i] * x[i])))
            random = x[i] ** 2 / (2.0 * qs[i] * (1.0 - x[i]))
            delay[i] = uniform + random
        fields = ["y", "Y", "optimumCycle", "lostTime",
                  "capacity", "degreeSaturation", "delay",
                  "meanDelay"]
        weighted = (float(np.sum(q * delay) / np.sum(q))
                    if np.all(np.isfinite(delay)) else np.inf)
        row = {
            "y": np.array([y]),
            "Y": np.array([[big_y]]),
            "optimumCycle": np.array([[c_opt]]),
            "lostTime": np.array([[lost]]),
            "capacity": np.array([capacity]),
            "degreeSaturation": np.array([x]),
            "delay": np.array([delay]),
            "meanDelay": np.array([[weighted]]),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [np.array([[cycle]]),
                                   np.array([greens]), info])

    help_text = (
        "[cycle, greens, info] = webstersignal(q, s, L [, cycle])\n"
        "زمان‌بندی بهینهٔ چراغ راهنمایی به روش وبستر: q(i) جریان "
        "بحرانی فاز i و s(i) جریان اشباع آن (خودرو بر ساعت) و L "
        "زمان تلف‌شدهٔ کل چرخه (ثانیه) است. با y=q./s و Y=sum(y) "
        "چرخهٔ بهینه C0=(1.5L+5)/(1-Y) و سبز هر فاز متناسب با "
        "y(i) از زمان سبز کل C-L سهم می‌برد؛ چرخهٔ چهارمِ "
        "اختیاری همان تقسیم را با چرخهٔ داده‌شده انجام می‌دهد. "
        "Y>=1 یعنی تقاطع فوق‌اشباع و خطاست. info نسبت‌های جریان، "
        "ظرفیت هر فاز، درجهٔ اشباع x=q/capacity و تأخیر وبستر هر "
        "فاز (جملهٔ یکنواخت و تصادفی، ثانیه بر خودرو) و میانگین "
        "وزنی تأخیر را می‌دهد.\n"
        "مثال: [cycle, greens, info] = webstersignal([900 450], "
        "[1800 1800], 10)")
    return {"webstersignal": (webstersignal, help_text, (-1, 3),
                              "جعبه‌ابزار مهندسی صنایع")}
