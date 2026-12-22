"""Phase 824: parking facility as an M/M/c/K birth-death system:
c spaces, K waiting places (K=0 is the Erlang-B loss system).
Stationary probabilities are built by the stable recurrence
p_n proportional to a^n/n! (n<=c) and a^n/(c! c^(n-c)) beyond,
normalised in log-free scaled form.  Outputs blocking, occupancy,
queue and waits via Little's law on admitted vehicles.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def parkingqueue(it, a):
        if not 3 <= len(a) <= 4:
            raise EvalError(
                "parkingqueue سه یا چهار ورودی می‌خواهد: "
                "[blocking, info] = parkingqueue(lambda, mu, c "
                "[, K])")
        vals = []
        for name, v in zip(("lambda", "mu", "c"), a[:3]):
            try:
                vals.append(float(H["scalar"](v)))
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    f"parkingqueue: {name} عدد است") from None
        lam, mu, c_f = vals
        if not np.isfinite(lam) or lam <= 0:
            raise EvalError(
                "parkingqueue: lambda نرخ ورود مثبت است")
        if not np.isfinite(mu) or mu <= 0:
            raise EvalError(
                "parkingqueue: mu نرخ خروج هر جای پارک مثبت است "
                "(وارون میانگین مدت توقف)")
        if c_f != int(c_f) or not 1 <= c_f <= 10000:
            raise EvalError(
                "parkingqueue: c شمار جاهای پارک، عدد صحیح "
                "مثبت است")
        c = int(c_f)
        k_wait = 0
        if len(a) == 4:
            try:
                k_f = float(H["scalar"](a[3]))
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    "parkingqueue: K شمار جای انتظار است") \
                    from None
            if k_f != int(k_f) or not 0 <= k_f <= 10000:
                raise EvalError(
                    "parkingqueue: K عدد صحیح نامنفی است")
            k_wait = int(k_f)
        offered = lam / mu
        total = c + k_wait
        # Unnormalised weights with periodic rescaling.
        weights = np.empty(total + 1)
        w = 1.0
        weights[0] = 1.0
        for n in range(1, total + 1):
            w *= offered / min(n, c)
            weights[n] = w
            if w > 1e250:
                weights[:n + 1] *= 1e-250
                w *= 1e-250
        probs = weights / np.sum(weights)
        blocking = float(probs[total])
        states = np.arange(total + 1, dtype=float)
        mean_occupied = float(np.sum(
            probs * np.minimum(states, c)))
        mean_queue = float(np.sum(
            probs * np.maximum(states - c, 0.0)))
        admitted = lam * (1.0 - blocking)
        mean_wait = mean_queue / admitted if admitted > 0 else 0.0
        fields = ["offeredLoad", "occupancy", "meanOccupied",
                  "meanQueue", "meanWait", "meanStay",
                  "admittedRate", "fullProb", "probs"]
        row = {
            "offeredLoad": np.array([[offered]]),
            "occupancy": np.array([[mean_occupied / c]]),
            "meanOccupied": np.array([[mean_occupied]]),
            "meanQueue": np.array([[mean_queue]]),
            "meanWait": np.array([[mean_wait]]),
            "meanStay": np.array([[mean_wait + 1.0 / mu]]),
            "admittedRate": np.array([[admitted]]),
            "fullProb": np.array(
                [[float(np.sum(probs[c:]))]]),
            "probs": np.array([probs]),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [np.array([[blocking]]), info])

    help_text = (
        "[blocking, info] = parkingqueue(lambda, mu, c [, K])\n"
        "پارکینگ و صف آن با مدل تولد–مرگ M/M/c/K: lambda نرخ "
        "ورود خودرو، mu نرخ خروج هر جای پارک (وارون میانگین مدت "
        "توقف)، c شمار جاهای پارک و K شمار جای انتظار در صف "
        "ورودی است (پیش‌فرض صفر، یعنی سامانهٔ اتلاف ارلانگ B که "
        "در آن خودروی رسیده به پارکینگ پر برمی‌گردد). blocking "
        "احتمال برگشت خودروی تازه‌رسیده است و info بار عرضه‌شده "
        "lambda/mu، نرخ اشغال، میانگین جاهای پر و طول صف، "
        "میانگین انتظار و ماندن خودروی پذیرفته‌شده (قانون "
        "لیتل)، نرخ پذیرش، احتمال پر بودن همهٔ جاها و توزیع "
        "پایای شمار خودروها را می‌دهد؛ واحد زمان lambda و mu "
        "باید یکی باشد.\n"
        "مثال: [blocking, info] = parkingqueue(20, 0.5, 50, 10)")
    return {"parkingqueue": (parkingqueue, help_text, (-1, 2),
                             "جعبه‌ابزار مهندسی صنایع")}
