"""Phase 899: retry with exponential backoff (retrybackoff).

Full-jitter exponential backoff: the cap before retry i is
min(maxDelay, base * factor^(i-1)) and the actual delay is drawn
uniformly from [0, cap] with a fixed seed, so the schedule is
reproducible and a thundering herd spreads itself out.  With a
per-attempt failure probability, info also carries the exact
probability of eventual success within the retry budget and the
expected number of retries and delay actually spent.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def scalar_of(value, name):
        try:
            return float(H["scalar"](value))
        except EvalError:
            raise EvalError(
                f"retrybackoff: {name} عدد اسکالر است") from None

    def retrybackoff(it, a):
        if not 4 <= len(a) <= 6:
            raise EvalError(
                "retrybackoff چهار تا شش ورودی می‌خواهد: "
                "[delays, info] = retrybackoff(base, factor, "
                "maxDelay, nRetries, seed, failProb)")
        base = scalar_of(a[0], "base")
        factor = scalar_of(a[1], "factor")
        max_delay = scalar_of(a[2], "maxDelay")
        retries_value = scalar_of(a[3], "nRetries")
        seed = 0
        fail_prob = 0.5
        if len(a) >= 5:
            seed_value = scalar_of(a[4], "seed")
            if seed_value != int(seed_value) or seed_value < 0:
                raise EvalError(
                    "retrybackoff: seed عدد صحیح نامنفی است")
            seed = int(seed_value)
        if len(a) == 6:
            fail_prob = scalar_of(a[5], "failProb")
        if base <= 0:
            raise EvalError("retrybackoff: base مثبت است")
        if factor < 1:
            raise EvalError(
                "retrybackoff: factor دست‌کم 1 است")
        if max_delay <= 0:
            raise EvalError("retrybackoff: maxDelay مثبت است")
        if retries_value != int(retries_value) \
                or not 1 <= retries_value <= 1000:
            raise EvalError(
                "retrybackoff: nRetries میان 1 و 1000 است")
        if not 0 <= fail_prob <= 1:
            raise EvalError(
                "retrybackoff: failProb میان 0 و 1 است")
        n_retries = int(retries_value)
        caps = np.array([
            min(max_delay, base * factor ** i)
            for i in range(n_retries)])
        rng = np.random.default_rng(seed)
        delays = rng.uniform(0.0, caps)
        # Retry i (1-based) happens iff the first i attempts fail;
        # its delay is spent with the same probability.
        reach = fail_prob ** np.arange(1, n_retries + 1)
        fields = ["caps", "totalDelay", "meanDelay",
                  "worstCaseTotal", "successProb",
                  "expectedRetries", "expectedDelay", "nRetries",
                  "seed", "failProb"]
        row = {
            "caps": np.array([caps]),
            "totalDelay": num(float(delays.sum())),
            "meanDelay": num(float(delays.mean())),
            "worstCaseTotal": num(float(caps.sum())),
            "successProb": num(1.0 - fail_prob ** (n_retries + 1)),
            "expectedRetries": num(float(reach.sum())),
            "expectedDelay": num(float((delays * reach).sum())),
            "nRetries": num(n_retries),
            "seed": num(seed),
            "failProb": num(fail_prob),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [np.array([delays]), info])

    return {
        "retrybackoff": (
            retrybackoff,
            "[delays, info] = retrybackoff(base, factor, "
            "maxDelay, nRetries, seed, failProb)\n"
            "تلاش دوباره با پس‌نشینی نمایی و لرزش کامل: سقف تأخیر "
            "پیش از تلاش i برابر min(maxDelay, base*factor^(i-1)) "
            "است و تأخیر واقعی با بذر ثابت seed (پیش‌فرض 0) "
            "یکنواخت از [0, cap] کشیده می‌شود تا برنامه "
            "بازتولیدپذیر باشد و گلهٔ هم‌زمان پخش شود. با احتمال "
            "شکست هر تلاش failProb (پیش‌فرض 0.5)، info احتمال "
            "دقیق موفقیت در بودجهٔ تلاش‌ها و امید ریاضی شمار "
            "تلاش‌ها و تأخیر صرف‌شده را نیز دارد.\n"
            "مثال: [delays, info] = retrybackoff(1, 2, 10, 5, 7, "
            "0.5)",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
