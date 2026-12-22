"""Phase 320: analytic M/G/1 priority queue (Cobham).

prioqueue (phase 200) simulates; this is the exact mean-value
theory.  Classes are ordered 1 = highest priority, Poisson
arrivals lambda_k, service mean s_k and second moment E[S_k^2].
With rho_k = lambda_k s_k, sigma_k = rho_1+...+rho_k and
W0_k = (1/2) sum_{i<=k} lambda_i E[S_i^2]:

  preemptive-resume mean response
    R_k = s_k/(1-sigma_{k-1})
          + W0_k / [(1-sigma_{k-1})(1-sigma_k)],
  nonpreemptive mean queue wait
    Wq_k = W0_K / [(1-sigma_{k-1})(1-sigma_k)],  R_k = Wq_k + s_k.

The preemptive formula charges class k only with work of classes
1..k (lower classes are invisible to it), the nonpreemptive one
with the residual of whoever is in service, W0_K.  One class
reduces to Pollaczek-Khinchine.  A class with sigma_k >= 1 is
unstable and returns Inf (higher classes may still be stable
under preemption); info.stable flags this per class.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def vec(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"preemptqueue: {name} باید بردار عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"preemptqueue: {name} باید بردار عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or min(a.shape) != 1:
            raise EvalError(f"preemptqueue: {name} بردار ناتهی می‌خواهد")
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"preemptqueue: {name} مقدار نامتناهی یا NaN دارد")
        return a.ravel()

    def preemptqueue(it, a):
        if len(a) not in (3, 4):
            raise EvalError(
                "preemptqueue سه یا چهار ورودی می‌خواهد: "
                "[R, info] = preemptqueue(lambda, svcMean, svc2, "
                "'preempt')")
        mode = "preempt"
        if len(a) == 4:
            t = H["text_of"](a[3])
            if t is None or t.strip().lower() not in (
                    "preempt", "nonpreempt"):
                raise EvalError(
                    "preemptqueue: حالت باید 'preempt' (قطع‌پذیر) "
                    "یا 'nonpreempt' باشد")
            mode = t.strip().lower()
        lam = vec("lambda", a[0])
        sbar = vec("svcMean", a[1])
        svc2 = vec("svc2", a[2])
        K = lam.size
        if sbar.size == 1:
            sbar = np.full(K, sbar[0])
        if svc2.size == 1:
            svc2 = np.full(K, svc2[0])
        if sbar.size != K or svc2.size != K:
            raise EvalError(
                "preemptqueue: lambda و svcMean و svc2 هم‌طول‌اند، "
                "یک مؤلفه برای هر کلاس (کلاس 1 بالاترین اولویت)؛ "
                "اسکالر برای همهٔ کلاس‌ها تکرار می‌شود")
        if np.any(lam <= 0):
            raise EvalError("preemptqueue: lambda نرخ ورود و مثبت است")
        if np.any(sbar <= 0):
            raise EvalError(
                "preemptqueue: svcMean میانگین زمان خدمت و مثبت است")
        if np.any(svc2 < sbar ** 2 - 1e-12):
            raise EvalError(
                "preemptqueue: svc2 گشتاور دوم خدمت E[S^2] است و "
                "از مربع میانگین کمتر نمی‌شود (واریانس منفی "
                "نمی‌شود)")
        rho = lam * sbar
        sigma = np.cumsum(rho)
        sigma_prev = np.concatenate([[0.0], sigma[:-1]])
        W0 = 0.5 * np.cumsum(lam * svc2)
        stable = sigma < 1.0
        R = np.full(K, np.inf)
        if mode == "preempt":
            R[stable] = (sbar[stable] / (1 - sigma_prev[stable])
                         + W0[stable]
                         / ((1 - sigma_prev[stable])
                            * (1 - sigma[stable])))
        else:
            # Nonpreemptive: every class waits behind the residual
            # of any class in service; unstable if total rho >= 1
            # for the lowest classes, sigma_k >= 1 in general.
            R[stable] = (W0[-1]
                         / ((1 - sigma_prev[stable])
                            * (1 - sigma[stable]))
                         + sbar[stable])
        wait = R - sbar
        L = lam * R
        info = H["StructArray"](
            ["wait", "rho", "sigma", "L", "stable", "mode",
             "utilization"],
            [[{"wait": wait.reshape(1, -1),
               "rho": rho.reshape(1, -1),
               "sigma": sigma.reshape(1, -1),
               "L": L.reshape(1, -1),
               "stable": stable.astype(float).reshape(1, -1),
               "mode": mode,
               "utilization": np.array([[float(sigma[-1])]])}]])
        return H["multi_out"](it, [R.reshape(1, -1), info])

    help_text = (
        "[R, info] = preemptqueue(lambda, svcMean, svc2, mode)\n"
        "صف اولویت‌دار M/G/1 تحلیلی با فرمول‌های کابهام: کلاس 1 "
        "بالاترین اولویت است، lambda(k) نرخ ورود پواسونی، "
        "svcMean(k) میانگین زمان خدمت و svc2(k) گشتاور دوم آن "
        "E[S^2] است (اسکالر برای همهٔ کلاس‌ها تکرار می‌شود؛ برای "
        "خدمت نمایی svc2=2*svcMean^2 و برای خدمت ثابت "
        "svc2=svcMean^2). mode برابر 'preempt' (پیش‌فرض، "
        "قطع‌پذیر با ادامهٔ خدمت) یا 'nonpreempt' است. R(k) "
        "میانگین زمان پاسخ کلاس k از ورود تا پایان خدمت است؛ در "
        "حالت قطع‌پذیر کلاس k فقط کار کلاس‌های 1 تا k را می‌بیند "
        "و کلاس‌های پایین‌تر برایش نامرئی‌اند، و تک‌کلاسه‌اش "
        "دقیقاً فرمول پولاچک-خینچین است. کلاسی با بار تجمعی "
        "sigma(k) بزرگ‌تر یا مساوی 1 ناپایدار است و R آن Inf "
        "می‌شود، هرچند کلاس‌های بالاتر در حالت قطع‌پذیر پایدار "
        "می‌مانند؛ info.wait انتظار در صف، info.L میانگین شمار "
        "در سیستم (قانون لیتل) و info.stable پایداری هر کلاس "
        "است. خروجی تکی همان R است.\n"
        "مثال: [R, info] = preemptqueue([0.3 0.4], [1 1], [2 2])")
    return {"preemptqueue": (preemptqueue, help_text, (-1, 2),
                              "جعبه‌ابزار مهندسی صنایع")}
