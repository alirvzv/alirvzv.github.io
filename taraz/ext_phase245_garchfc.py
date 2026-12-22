"""Phase 245: multi-step GARCH(1,1) variance forecasting."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]

    def _scalar(v, name):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) \
                or arr.size != 1:
            raise EvalError(f"garchfc: {name} باید اسکالر عددی حقیقی باشد")
        x = float(np.asarray(arr, dtype=float).ravel()[0])
        if not np.isfinite(x):
            raise EvalError(f"garchfc: {name} نباید نامتناهی باشد")
        return x

    def garchfc(it, a):
        if len(a) != 6:
            raise EvalError(
                "garchfc شش ورودی می‌خواهد: garchfc(omega, alpha, beta, "
                "lastVar, lastResid, horizon)")
        omega = _scalar(a[0], "omega")
        alpha = _scalar(a[1], "alpha")
        beta = _scalar(a[2], "beta")
        last_var = _scalar(a[3], "lastVar (واریانس شرطی واپسین دوره)")
        last_resid = _scalar(a[4], "lastResid (باقیماندهٔ واپسین دوره)")
        horizon = _scalar(a[5], "horizon (افق پیش‌بینی)")
        if omega <= 0:
            raise EvalError("garchfc: omega باید مثبت باشد")
        if alpha < 0 or beta < 0:
            raise EvalError("garchfc: alpha و beta نمی‌توانند منفی باشند")
        if alpha + beta >= 1:
            raise EvalError(
                "garchfc: alpha+beta باید کوچک‌تر از 1 باشد؛ وگرنه "
                "فرایند مانا نیست و واریانس بلندمدت وجود ندارد")
        if last_var <= 0:
            raise EvalError("garchfc: lastVar باید مثبت باشد")
        if horizon != int(horizon) or horizon < 1 or horizon > 100000:
            raise EvalError(
                "garchfc: horizon شمار گام‌های پیش‌بینی است "
                "(عدد صحیح مثبت)")
        horizon = int(horizon)
        var = np.empty(horizon)
        var[0] = omega + alpha * last_resid ** 2 + beta * last_var
        persist = alpha + beta
        for h in range(1, horizon):
            var[h] = omega + persist * var[h - 1]
        return multi_out(it, [var.reshape(-1, 1),
                              np.sqrt(var).reshape(-1, 1)])

    help_text = (
        "[varForecast, volForecast] = garchfc(omega, alpha, beta, "
        "lastVar, lastResid, horizon)\n"
        "پیش‌بینی چندگامهٔ واریانس شرطی GARCH(1,1): گام نخست "
        "omega+alpha*lastResid^2+beta*lastVar و گام‌های بعد بازگشت به "
        "واریانس بلندمدت omega/(1-alpha-beta). خروجی دوم نوسان "
        "(جذر واریانس) هر گام است؛ هر دو بردار ستونی به طول horizon.\n"
        "مثال: [v, s] = garchfc(0.00001, 0.08, 0.9, 0.0004, 0.02, 10)")
    return {"garchfc": (garchfc, help_text, (6, 2),
                        "مالی و اقتصادسنجی")}
