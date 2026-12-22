"""Phase 829: analytic runway capacity from aircraft mix and
separation minima.  For leader class i and follower class j the
time separation is max(runway occupancy of i, distance
separation s_ij / approach speed of j); capacity is 3600 over the
mix-weighted mean separation.  With a demand rate, mean delay
follows the M/G/1 Pollaczek-Khinchine formula using the first
two moments of the separation-time distribution.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def runwaycap(it, a):
        if not 4 <= len(a) <= 5:
            raise EvalError(
                "runwaycap چهار یا پنج ورودی می‌خواهد: "
                "[capacity, info] = runwaycap(p, v, sep, rot "
                "[, demand])")
        try:
            mix = np.asarray(H["as_array"](a[0]),
                             dtype=float).ravel()
            speed = np.asarray(H["as_array"](a[1]),
                               dtype=float).ravel()
            sep = np.asarray(H["as_array"](a[2]), dtype=float)
            rot = np.asarray(H["as_array"](a[3]),
                             dtype=float).ravel()
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                "runwaycap: همهٔ ورودی‌ها عددی‌اند") from None
        k = mix.size
        if k == 0 or speed.size != k or rot.size != k \
                or sep.shape != (k, k):
            raise EvalError(
                "runwaycap: p و v و rot هم‌اندازه‌اند (یک مؤلفه "
                "برای هر ردهٔ هواپیما) و sep ماتریس مربعی "
                "جدایی رده‌هاست")
        for name, arr in (("p", mix), ("v", speed), ("sep", sep),
                          ("rot", rot)):
            if not np.all(np.isfinite(arr)):
                raise EvalError(
                    f"runwaycap: {name} مقدار نامتناهی دارد")
        if np.any(mix < 0) or abs(float(np.sum(mix)) - 1.0) > 1e-9:
            raise EvalError(
                "runwaycap: p سهم رده‌ها از ترافیک است و "
                "مجموعش ۱ است")
        if np.any(speed <= 0):
            raise EvalError(
                "runwaycap: v سرعت تقرب هر رده، مثبت است")
        if np.any(sep < 0) or np.any(rot < 0):
            raise EvalError(
                "runwaycap: جدایی و زمان اشغال باند نامنفی‌اند")
        # time_sep[i,j]: leader i, follower j.
        time_sep = np.maximum(rot[:, None], sep / speed[None, :])
        weights = np.outer(mix, mix)
        mean_sep = float(np.sum(weights * time_sep))
        if mean_sep <= 0:
            raise EvalError(
                "runwaycap: جدایی زمانی میانگین صفر است؛ ظرفیت "
                "بی‌نهایت معنا ندارد")
        capacity = 3600.0 / mean_sep
        second = float(np.sum(weights * time_sep ** 2))
        if len(a) == 5:
            try:
                demand = float(H["scalar"](a[4]))
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    "runwaycap: demand نرخ تقاضاست") from None
            if not np.isfinite(demand) or demand < 0:
                raise EvalError(
                    "runwaycap: demand عدد نامنفی است "
                    "(هواپیما بر ساعت)")
            rho = demand / capacity
            if rho >= 1.0:
                mean_delay = np.inf
            else:
                lam = demand / 3600.0
                mean_delay = lam * second / (2.0 * (1.0 - rho))
        else:
            demand = np.nan
            rho = np.nan
            mean_delay = np.nan
        fields = ["meanSeparation", "timeSeparation", "demand",
                  "utilization", "meanDelay"]
        row = {
            "meanSeparation": np.array([[mean_sep]]),
            "timeSeparation": time_sep,
            "demand": np.array([[demand]]),
            "utilization": np.array([[rho]]),
            "meanDelay": np.array([[mean_delay]]),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [np.array([[capacity]]), info])

    help_text = (
        "[capacity, info] = runwaycap(p, v, sep, rot [, demand])\n"
        "ظرفیت تحلیلی باند فرودگاه از ترکیب ناوگان و جدایی‌های "
        "کمینه: p(i) سهم ردهٔ i از ترافیک، v(i) سرعت تقرب آن، "
        "sep(i,j) جدایی فاصله‌ای لازم وقتی i جلو و j پشت سر "
        "است و rot(i) زمان اشغال باند ردهٔ i است؛ واحد فاصله و "
        "سرعت و زمان باید سازگار باشند (مثلاً متر، متر بر ثانیه "
        "و ثانیه). جدایی زمانی هر جفت max(rot(i), sep(i,j)/v(j)) "
        "و ظرفیت 3600 تقسیم بر میانگین وزن‌دار آن با وزن "
        "p(i)*p(j) است (هواپیما بر ساعت). demand اختیاری نرخ "
        "تقاضاست و تأخیر میانگین با فرمول پولاچِک–خینچین M/G/1 "
        "از دو گشتاور توزیع جدایی زمانی به دست می‌آید؛ تقاضای "
        "برابر یا بیش از ظرفیت تأخیر بی‌نهایت می‌دهد. info "
        "جدایی میانگین، ماتریس جدایی زمانی، بهره‌وری و تأخیر "
        "را می‌دهد.\n"
        "مثال: [capacity, info] = runwaycap([0.7 0.3], [70 55], "
        "[5600 7400; 4600 5600], [50 45], 30)")
    return {"runwaycap": (runwaycap, help_text, (-1, 2),
                          "جعبه‌ابزار مهندسی صنایع")}
