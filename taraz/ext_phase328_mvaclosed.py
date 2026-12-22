"""Phase 328: closed queueing network by Mean Value Analysis.

queuenet2 (phase 232) solves Gordon-Newell networks by Buzen
convolution; MVA (Reiser-Lavenberg) reaches the same product-form
means by the arrival theorem: a job arriving at node i in a
network of n jobs sees the steady state of n-1 jobs, so with
service demand D_i = visits_i * mean service_i,

    R_i(n) = D_i (1 + Q_i(n-1))   queueing node (FCFS/PS)
    R_i(n) = D_i                  delay (infinite-server) node
    X(n)   = n / sum_i R_i(n),    Q_i(n) = X(n) R_i(n),

recursed from Q(0) = 0.  The whole population curve 1..N is
returned, so the knee where throughput saturates at the
bottleneck bound 1/max D_i is directly visible.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def vec(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"mvaclosed: {name} باید بردار عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"mvaclosed: {name} باید بردار عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or min(a.shape) != 1:
            raise EvalError(f"mvaclosed: {name} بردار ناتهی می‌خواهد")
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"mvaclosed: {name} مقدار نامتناهی یا NaN دارد")
        return a.ravel()

    def mvaclosed(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "mvaclosed دو یا سه ورودی می‌خواهد: "
                "[X, R, Q, info] = mvaclosed(D, N, isDelay)")
        D = vec("D", a[0])
        N = H["scalar"](a[1])
        m = D.size
        if np.any(D < 0) or D.sum() <= 0:
            raise EvalError(
                "mvaclosed: D تقاضای خدمت هر گره "
                "(بازدید ضرب‌در میانگین خدمت) و نامنفی با مجموع "
                "مثبت است")
        if not np.isfinite(N) or N < 1 or N != round(N):
            raise EvalError(
                "mvaclosed: N جمعیت شبکه، صحیح و مثبت است")
        N = int(N)
        if N > 100000:
            raise EvalError(
                "mvaclosed: N برای منحنی کامل جمعیت بزرگ است؛ "
                "سقف 100000 است")
        is_delay = np.zeros(m, dtype=bool)
        if len(a) == 3:
            flags = vec("isDelay", a[2])
            if flags.size != m or np.any((flags != 0)
                                         & (flags != 1)):
                raise EvalError(
                    "mvaclosed: isDelay بردار صفر و یک هم‌طول D "
                    "است؛ یک یعنی گره تأخیری بی‌نهایت‌سروره")
            is_delay = flags == 1
        Q = np.zeros(m)
        R = D.copy()
        X = 0.0
        X_curve = np.zeros(N)
        R_curve = np.zeros(N)
        for n in range(1, N + 1):
            R = np.where(is_delay, D, D * (1 + Q))
            X = n / R.sum()
            Q = X * R
            X_curve[n - 1] = X
            R_curve[n - 1] = R.sum()
        queueing_D = D[~is_delay]
        bottleneck = (1.0 / queueing_D.max()
                      if queueing_D.size and queueing_D.max() > 0
                      else float("inf"))
        info = H["StructArray"](
            ["XbyN", "RbyN", "bottleneckX", "utilization",
             "responseTotal"],
            [[{"XbyN": X_curve.reshape(1, -1),
               "RbyN": R_curve.reshape(1, -1),
               "bottleneckX": np.array([[float(bottleneck)]]),
               "utilization": (X * D).reshape(1, -1),
               "responseTotal": np.array([[float(R.sum())]])}]])
        return H["multi_out"](
            it, [np.array([[float(X)]]), R.reshape(1, -1),
                 Q.reshape(1, -1), info])

    help_text = (
        "[X, R, Q, info] = mvaclosed(D, N, isDelay)\n"
        "شبکهٔ صف بستهٔ تک‌کلاسه با تحلیل مقدار میانگین MVA: "
        "D(i) تقاضای خدمت گره i (شمار بازدید ضرب‌در میانگین زمان "
        "خدمت)، N جمعیت ثابت شبکه و isDelay بردار صفر و یک "
        "اختیاری است که گره‌های تأخیری بی‌نهایت‌سروره (مانند زمان "
        "فکر کاربر) را مشخص می‌کند. قضیهٔ ورود می‌گوید کار "
        "واردشونده به گره، شبکهٔ N-1 کاری را می‌بیند، پس "
        "R(i)=D(i)*(1+Q(i)) برای گره صف‌دار و R(i)=D(i) برای گره "
        "تأخیری و بازگشت از جمعیت صفر تا N دقیقاً میانگین‌های "
        "فرم‌ضربی گوردون-نیول را می‌دهد. X گذردهی سیستم، R(i) "
        "زمان پاسخ گره i و Q(i) میانگین شمار در آن گره است و "
        "مجموع Q برابر N می‌شود؛ info.XbyN و info.RbyN منحنی "
        "کامل جمعیت 1 تا N و info.bottleneckX کران گذردهی "
        "1/max(D) گره گلوگاه است تا زانوی اشباع دیده شود. خروجی "
        "تکی همان X است.\n"
        "مثال: [X, R, Q, info] = mvaclosed([0.1 0.05 5], 20, "
        "[0 0 1])")
    return {"mvaclosed": (mvaclosed, help_text, (-1, 4),
                           "جعبه‌ابزار مهندسی صنایع")}
