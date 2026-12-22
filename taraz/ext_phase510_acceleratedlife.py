"""Phase 510: accelerated life test, Weibull regression.

Common-shape Weibull with log eta linear in 1/T (Arrhenius, stress
in kelvin) or log stress (inverse power law), fitted by censored
maximum likelihood and extrapolated to a use stress with a delta-
method confidence interval and per-level acceleration factors.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _vec(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"acceleratedlife: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a) or a.ndim != 2 or min(a.shape) != 1 \
                or a.size == 0:
            raise EvalError(
                f"acceleratedlife: {what} باید بردار ناتهی حقیقی باشد")
        a = np.asarray(a, dtype=float).ravel()
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"acceleratedlife: {what} نباید NaN یا Inf داشته باشد")
        return a

    def acceleratedlife(it, a):
        if len(a) not in (4, 5):
            raise EvalError(
                "acceleratedlife چهار یا پنج ورودی می‌خواهد: "
                "[etaUse, beta, summary, table] = acceleratedlife"
                "(stress, times, failed, useStress, model)")
        stress = _vec(a[0], "stress (تنش یا دمای هر واحد)")
        times = _vec(a[1], "times (زمان مشاهده)")
        failed = _vec(a[2], "failed (1 خرابی، 0 سانسور)")
        use_mat = _vec(a[3], "useStress (تنش بهره‌برداری)")
        if not (stress.size == times.size == failed.size):
            raise EvalError(
                "acceleratedlife: stress و times و failed هم‌اندازه‌اند")
        if use_mat.size != 1:
            raise EvalError("acceleratedlife: useStress اسکالر است")
        use_stress = float(use_mat[0])
        model = "arrhenius"
        if len(a) == 5:
            model = H["text_of"](a[4])
            if model is None or model.strip().lower() not in (
                    "arrhenius", "power"):
                raise EvalError(
                    "acceleratedlife: model باید 'arrhenius' (دما به "
                    "کلوین) یا 'power' (قانون توان وارون) باشد")
            model = model.strip().lower()
        if np.any(stress <= 0) or use_stress <= 0:
            raise EvalError("acceleratedlife: تنش‌ها باید مثبت باشند")
        if np.any(times <= 0):
            raise EvalError("acceleratedlife: زمان‌ها باید مثبت باشند")
        if np.any((failed != 0) & (failed != 1)):
            raise EvalError("acceleratedlife: failed بردار 0 و 1 است")
        levels = np.unique(stress)
        if levels.size < 2:
            raise EvalError(
                "acceleratedlife: دست‌کم دو سطح تنش لازم است تا شیب "
                "شتاب شناسایی شود")
        if failed.sum() < 3:
            raise EvalError(
                "acceleratedlife: دست‌کم سه خرابی لازم است")
        phi = 1.0 / stress if model == "arrhenius" else np.log(stress)
        phi_use = 1.0 / use_stress if model == "arrhenius" \
            else math.log(use_stress)
        # Centre phi for conditioning; a is reported uncentred.
        phi_c = float(phi.mean())
        x = phi - phi_c
        log_t = np.log(times)
        r = float(failed.sum())

        def neg_loglik(theta):
            a0, b, log_beta = theta
            beta = math.exp(log_beta)
            log_eta = a0 + b * x
            z = beta * (log_t - log_eta)
            if np.any(z > 700):
                return 1e100
            ll = (r * log_beta
                  + float(np.sum(failed * (-beta * log_eta
                                           + (beta - 1.0) * log_t)))
                  - float(np.sum(np.exp(z))))
            return -ll

        from scipy.optimize import minimize
        # Starts: flat slope, and log-time regression slope on failures.
        starts = []
        a_start = float(np.log(np.median(times)))
        starts.append(np.array([a_start, 0.0, 0.0]))
        if failed.sum() >= 2 and np.std(x[failed == 1]) > 0:
            slope = float(np.polyfit(x[failed == 1],
                                     log_t[failed == 1], 1)[0])
            starts.append(np.array([a_start, slope, 0.0]))
            starts.append(np.array([a_start, slope, math.log(2.0)]))
        best = None
        for s0 in starts:
            res = minimize(neg_loglik, s0, method="Nelder-Mead",
                           options={"maxiter": 4000, "xatol": 1e-10,
                                    "fatol": 1e-10})
            res = minimize(neg_loglik, res.x, method="BFGS")
            if best is None or res.fun < best.fun:
                best = res
        a0, b, log_beta = (float(v) for v in best.x)
        beta = math.exp(log_beta)
        a_uncentred = a0 - b * phi_c
        log_eta_use = a0 + b * (phi_use - phi_c)
        eta_use = math.exp(log_eta_use)
        # Observed information and delta method for log eta at use.
        theta = best.x
        steps = np.array([1e-5, 1e-5 * max(1.0, abs(b)), 1e-5])
        hess = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                ei = np.zeros(3)
                ej = np.zeros(3)
                ei[i] = steps[i]
                ej[j] = steps[j]
                hess[i, j] = (neg_loglik(theta + ei + ej)
                              - neg_loglik(theta + ei - ej)
                              - neg_loglik(theta - ei + ej)
                              + neg_loglik(theta - ei - ej)) \
                    / (4.0 * steps[i] * steps[j])
        try:
            cov = np.linalg.inv(hess)
        except np.linalg.LinAlgError:
            raise EvalError(
                "acceleratedlife: ماتریس اطلاعات وارون‌پذیر نیست") \
                from None
        grad = np.array([1.0, phi_use - phi_c, 0.0])
        var_log_eta = float(grad @ cov @ grad)
        if var_log_eta < 0:
            raise EvalError(
                "acceleratedlife: واریانس برآورد منفی شد؛ داده‌ها "
                "شناسایی‌پذیر نیستند")
        se_log_eta = math.sqrt(var_log_eta)
        z = 1.959963984540054
        ci_eta = eta_use * np.exp(np.array([-z, z]) * se_log_eta)
        table_rows = []
        for lev in levels:
            phi_lev = 1.0 / lev if model == "arrhenius" else math.log(lev)
            eta_lev = math.exp(a0 + b * (phi_lev - phi_c))
            mask = stress == lev
            table_rows.append([lev, eta_lev, eta_use / eta_lev,
                               float(mask.sum()),
                               float(failed[mask].sum())])
        table = np.asarray(table_rows)
        fields = ["etaUse", "beta", "a", "b", "B10Use", "medianUse",
                  "ciEtaUse", "seLogEtaUse", "logLik", "extrapolated",
                  "model"]
        summary = H["StructArray"](fields, [[{
            "etaUse": np.array([[eta_use]]),
            "beta": np.array([[beta]]),
            "a": np.array([[a_uncentred]]),
            "b": np.array([[b]]),
            "B10Use": np.array(
                [[eta_use * (-math.log(0.9)) ** (1.0 / beta)]]),
            "medianUse": np.array(
                [[eta_use * math.log(2.0) ** (1.0 / beta)]]),
            "ciEtaUse": ci_eta.reshape(1, -1),
            "seLogEtaUse": np.array([[se_log_eta]]),
            "logLik": np.array([[-float(best.fun)]]),
            "extrapolated": H["logical_scalar"](
                use_stress < levels.min() or use_stress > levels.max()),
            "model": model,
        }]])
        return H["multi_out"](it, [np.array([[eta_use]]),
                                   np.array([[beta]]), summary, table])

    help_text = (
        "[etaUse, beta, summary, table] = acceleratedlife(stress, "
        "times, failed, useStress, model)\n"
        "آزمون عمر شتاب‌یافته با وایبول شکل مشترک و log(eta) خطی در "
        "1/T برای مدل 'arrhenius' (stress دما به کلوین) یا در "
        "log(stress) برای قانون توان وارون 'power'؛ برازش درست‌نمایی "
        "بیشینه با سانسور راست و برون‌یابی به تنش بهره‌برداری "
        "useStress. etaUse مقیاس عمر در شرایط بهره‌برداری، summary "
        "عمر B10 و میانه و فاصلهٔ اطمینان دلتا برای etaUse و ضرایب "
        "a و b را دارد و table برای هر سطح تنش eta همان سطح و ضریب "
        "شتاب etaUse/etaLevel و شمار واحد و خرابی را می‌دهد.\n"
        "مثال: [e, b, s, t] = acceleratedlife([400 400 450 450], "
        "[900 1400 300 520], [1 1 1 1], 350)")
    return {"acceleratedlife": (acceleratedlife, help_text, (-1, 4),
                                "جعبه‌ابزار مهندسی صنایع")}
