"""Phase 830: port berth capacity and ship queueing, M/M/c with
an Allen-Cunneen M/G/c correction.  Erlang-C probability of
waiting from the stable Erlang-B recursion; mean queue wait
Wq = Pw/(c*mu-lambda), scaled by (1+cv^2)/2 for service-time
coefficient of variation cv (cv=1 is exact M/M/c).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def berthcap(it, a):
        if not 3 <= len(a) <= 4:
            raise EvalError(
                "berthcap سه یا چهار ورودی می‌خواهد: "
                "[capacity, info] = berthcap(lambda, mu, c "
                "[, cv])")
        vals = []
        for name, v in zip(("lambda", "mu", "c"), a[:3]):
            try:
                vals.append(float(H["scalar"](v)))
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    f"berthcap: {name} عدد است") from None
        lam, mu, c_f = vals
        if not np.isfinite(lam) or lam <= 0:
            raise EvalError(
                "berthcap: lambda نرخ ورود کشتی مثبت است")
        if not np.isfinite(mu) or mu <= 0:
            raise EvalError(
                "berthcap: mu نرخ خدمت هر اسکله مثبت است "
                "(وارون میانگین زمان پهلوگیری)")
        if c_f != int(c_f) or not 1 <= c_f <= 10000:
            raise EvalError(
                "berthcap: c شمار اسکله‌ها، عدد صحیح مثبت است")
        c = int(c_f)
        cv = 1.0
        if len(a) == 4:
            try:
                cv = float(H["scalar"](a[3]))
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    "berthcap: cv ضریب تغییرات زمان خدمت است") \
                    from None
            if not np.isfinite(cv) or cv < 0:
                raise EvalError("berthcap: cv عدد نامنفی است")
        capacity = c * mu
        rho = lam / capacity
        if rho >= 1.0:
            raise EvalError(
                "berthcap: نرخ ورود به ظرفیت اسکله‌ها رسیده یا "
                "از آن گذشته است؛ صف ناپایدار است و اسکلهٔ "
                "بیشتر یا خدمت سریع‌تر لازم است")
        offered = lam / mu
        # Erlang B by the stable recursion, then Erlang C.
        erlang_b = 1.0
        for n in range(1, c + 1):
            erlang_b = (offered * erlang_b
                        / (n + offered * erlang_b))
        p_wait = erlang_b / (1.0 - rho * (1.0 - erlang_b))
        wq = p_wait / (capacity - lam) * (1.0 + cv * cv) / 2.0
        lq = lam * wq
        fields = ["utilization", "pWait", "meanWaitQueue",
                  "meanQueue", "meanTurnaround", "meanShips",
                  "offeredLoad"]
        row = {
            "utilization": np.array([[rho]]),
            "pWait": np.array([[p_wait]]),
            "meanWaitQueue": np.array([[wq]]),
            "meanQueue": np.array([[lq]]),
            "meanTurnaround": np.array([[wq + 1.0 / mu]]),
            "meanShips": np.array([[lq + offered]]),
            "offeredLoad": np.array([[offered]]),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [np.array([[capacity]]), info])

    help_text = (
        "[capacity, info] = berthcap(lambda, mu, c [, cv])\n"
        "ظرفیت اسکلهٔ بندر و صف کشتی‌ها با مدل M/M/c: lambda "
        "نرخ ورود کشتی، mu نرخ خدمت هر اسکله (وارون میانگین "
        "زمان پهلوگیری و تخلیه) و c شمار اسکله‌هاست؛ واحد زمان "
        "lambda و mu یکی است (مثلاً کشتی بر روز). capacity=c*mu "
        "بیشینهٔ گذردهی پایدار است و رسیدن lambda به آن خطای "
        "ناپایداری است. احتمال انتظار ارلانگ C از بازگشت "
        "پایدار ارلانگ B و میانگین انتظار صف "
        "Pw/(c*mu-lambda) است؛ cv اختیاری ضریب تغییرات زمان "
        "خدمت است و با تصحیح آلن–کونین (1+cv^2)/2 مدل M/G/c را "
        "تقریب می‌زند (cv=1 همان M/M/c دقیق). info بهره‌وری "
        "اسکله، احتمال انتظار، میانگین انتظار و طول صف، زمان "
        "گردش کشتی و شمار کشتی‌های حاضر را می‌دهد.\n"
        "مثال: [capacity, info] = berthcap(3, 1, 4)")
    return {"berthcap": (berthcap, help_text, (-1, 2),
                         "جعبه‌ابزار مهندسی صنایع")}
