"""Phase 402: hmc - Hamiltonian Monte Carlo sampler.

Samples from a target given by its log density logp(x) (x a column
vector) with leapfrog integration of Hamilton's equations and a
Metropolis accept/reject on the total energy.  The gradient is a
central finite difference, so any differentiable log density works
without the user supplying derivatives.  Step size and leapfrog
count are explicit; the acceptance rate in info diagnoses tuning.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what, allow_neg_inf=False):
        try:
            a = as_array(v)
        except EvalError:
            raise EvalError(f"hmc: {what} ماتریس عددی است") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0 \
                or np.iscomplexobj(a):
            raise EvalError(f"hmc: {what} ماتریس عددی حقیقی ناتهی است")
        a = np.asarray(a, dtype=float)
        if allow_neg_inf:
            if np.any(np.isnan(a)) or np.any(a == np.inf):
                raise EvalError(f"hmc: {what} نباید NaN یا +Inf باشد")
        elif not np.all(np.isfinite(a)):
            raise EvalError(f"hmc: {what} باید متناهی باشد")
        return a

    def scal(v, what):
        a = mat(v, what)
        if a.size != 1:
            raise EvalError(f"hmc: {what} اسکالر است")
        return float(a.ravel()[0])

    def hmc(it, a):
        if not 3 <= len(a) <= 7:
            raise EvalError(
                "hmc سه تا هفت ورودی می‌خواهد: [samples, info] = "
                "hmc(logp, x0, nIter [, seed, stepSize, nLeap, burnIn])")
        fun = a[0]
        if not (isinstance(fun, str)
                or type(fun).__name__ == "FunctionHandle"):
            raise EvalError("hmc: logp دستگیرهٔ تابع لگاریتم چگالی است، "
                            "مثل @(x) -0.5*sum(x.^2)")
        x0v = mat(a[1], "x0")
        if min(x0v.shape) != 1:
            raise EvalError("hmc: x0 بردار نقطهٔ آغاز است")
        x = x0v.ravel().copy()
        d = len(x)
        n_iter_f = scal(a[2], "nIter")
        if n_iter_f != int(n_iter_f) or not 10 <= n_iter_f <= 200000:
            raise EvalError("hmc: nIter عدد صحیح میان 10 و 200000 است")
        n_iter = int(n_iter_f)
        seed = scal(a[3], "seed") if len(a) >= 4 else 0.0
        if seed != int(seed) or seed < 0:
            raise EvalError("hmc: seed عدد صحیح نامنفی است")
        step = scal(a[4], "stepSize") if len(a) >= 5 else 0.1
        if step <= 0:
            raise EvalError("hmc: stepSize گام leapfrog و مثبت است")
        leap_f = scal(a[5], "nLeap") if len(a) >= 6 else 10.0
        if leap_f != int(leap_f) or not 1 <= leap_f <= 10000:
            raise EvalError("hmc: nLeap عدد صحیح میان 1 و 10000 است")
        n_leap = int(leap_f)
        burn_f = scal(a[6], "burnIn") if len(a) >= 7 else 0.0
        if burn_f != int(burn_f) or burn_f < 0:
            raise EvalError("hmc: burnIn عدد صحیح نامنفی است")
        burn = int(burn_f)

        def logp(xv):
            if isinstance(fun, str):
                out = it.call_named(fun, [xv.reshape(-1, 1).copy()], 1)
            else:
                out = it.call_handle(fun, [xv.reshape(-1, 1).copy()], 1)
            arr = mat(out, "خروجی logp", allow_neg_inf=True)
            if arr.size != 1:
                raise EvalError("hmc: logp باید اسکالر برگرداند")
            return float(arr.ravel()[0])

        def grad(xv):
            g = np.empty(d)
            for j in range(d):
                h = 1e-6 * max(1.0, abs(xv[j]))
                xp = xv.copy(); xp[j] += h
                xm = xv.copy(); xm[j] -= h
                g[j] = (logp(xp) - logp(xm)) / (2 * h)
            return g

        cur_lp = logp(x)
        if not np.isfinite(cur_lp):
            raise EvalError("hmc: logp در نقطهٔ آغاز متناهی نیست")
        rng = np.random.default_rng(int(seed))
        samples = np.empty((n_iter, d))
        accepted = 0
        total = burn + n_iter
        for sweep in range(total):
            p0 = rng.standard_normal(d)
            x_new = x.copy()
            p_new = p0 + 0.5 * step * grad(x_new)
            for step_i in range(n_leap):
                x_new = x_new + step * p_new
                if step_i != n_leap - 1:
                    p_new = p_new + step * grad(x_new)
            p_new = p_new + 0.5 * step * grad(x_new)
            new_lp = logp(x_new)
            # Hamiltonian H = -logp + |p|^2/2; accept with
            # min(1, exp(H_old - H_new)).  A non-finite proposal
            # (divergence) is simply rejected.
            if np.isfinite(new_lp) and np.all(np.isfinite(x_new)):
                log_alpha = (new_lp - 0.5 * float(p_new @ p_new)
                             - cur_lp + 0.5 * float(p0 @ p0))
                if np.log(rng.random()) < min(0.0, log_alpha):
                    x = x_new
                    cur_lp = new_lp
                    if sweep >= burn:
                        accepted += 1
            if sweep >= burn:
                samples[sweep - burn] = x

        row = {
            "acceptRate": num(accepted / n_iter),
            "mean": samples.mean(axis=0).reshape(1, -1),
            "sd": samples.std(axis=0, ddof=1).reshape(1, -1),
            "stepSize": num(step),
            "nLeap": num(n_leap),
            "nIter": num(n_iter),
            "burnIn": num(burn),
        }
        info = StructArray(list(row), [[row]])
        return multi_out(it, [samples, info])

    help_text = (
        "[samples, info] = hmc(logp, x0, nIter [, seed, stepSize, "
        "nLeap, burnIn])\n"
        "نمونه‌برداری همیلتونی (HMC) از توزیعی با لگاریتم چگالی "
        "logp(x) که x بردار ستونی است؛ گرادیان با تفاضل مرکزی حساب "
        "می‌شود و مسیر leapfrog با گام stepSize و nLeap گام پیموده "
        "می‌شود، سپس پذیرش متروپلیس بر انرژی کل انجام می‌گیرد. "
        "samples ماتریس nIter در d و info نرخ پذیرش و میانگین و "
        "انحراف نمونه‌هاست؛ نرخ پذیرش نزدیک 0.65 تا 0.9 نشانهٔ "
        "تنظیم درست گام است.\n"
        "مثال: logp = @(x) -0.5*((x(1)-2)^2/0.25 + (x(2)+1)^2); "
        "[s, info] = hmc(logp, [0; 0], 500, 42, 0.15, 12, 200)")
    return {"hmc": (hmc, help_text, (-1, 2), "آمار و احتمال")}
