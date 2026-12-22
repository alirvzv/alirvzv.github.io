"""Phase 403: nuts - No-U-Turn Sampler (Hoffman & Gelman, 2014).

Efficient NUTS (their Algorithm 6): the leapfrog trajectory is
doubled in a random direction until it starts to turn back on
itself, and the next state is drawn from the slice-valid points of
the whole trajectory.  Trajectory length therefore adapts itself;
only the step size is left to the user.  The gradient is a central
finite difference of the supplied log density.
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
            raise EvalError(f"nuts: {what} ماتریس عددی است") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0 \
                or np.iscomplexobj(a):
            raise EvalError(f"nuts: {what} ماتریس عددی حقیقی ناتهی است")
        a = np.asarray(a, dtype=float)
        if allow_neg_inf:
            if np.any(np.isnan(a)) or np.any(a == np.inf):
                raise EvalError(f"nuts: {what} نباید NaN یا +Inf باشد")
        elif not np.all(np.isfinite(a)):
            raise EvalError(f"nuts: {what} باید متناهی باشد")
        return a

    def scal(v, what):
        a = mat(v, what)
        if a.size != 1:
            raise EvalError(f"nuts: {what} اسکالر است")
        return float(a.ravel()[0])

    def nuts(it, a):
        if not 3 <= len(a) <= 6:
            raise EvalError(
                "nuts سه تا شش ورودی می‌خواهد: [samples, info] = "
                "nuts(logp, x0, nIter [, seed, stepSize, burnIn])")
        fun = a[0]
        if not (isinstance(fun, str)
                or type(fun).__name__ == "FunctionHandle"):
            raise EvalError("nuts: logp دستگیرهٔ تابع لگاریتم چگالی "
                            "است، مثل @(x) -0.5*sum(x.^2)")
        x0v = mat(a[1], "x0")
        if min(x0v.shape) != 1:
            raise EvalError("nuts: x0 بردار نقطهٔ آغاز است")
        theta = x0v.ravel().copy()
        d = len(theta)
        n_iter_f = scal(a[2], "nIter")
        if n_iter_f != int(n_iter_f) or not 10 <= n_iter_f <= 100000:
            raise EvalError("nuts: nIter عدد صحیح میان 10 و 100000 است")
        n_iter = int(n_iter_f)
        seed = scal(a[3], "seed") if len(a) >= 4 else 0.0
        if seed != int(seed) or seed < 0:
            raise EvalError("nuts: seed عدد صحیح نامنفی است")
        step = scal(a[4], "stepSize") if len(a) >= 5 else 0.1
        if step <= 0:
            raise EvalError("nuts: stepSize گام leapfrog و مثبت است")
        burn_f = scal(a[5], "burnIn") if len(a) >= 6 else 0.0
        if burn_f != int(burn_f) or burn_f < 0:
            raise EvalError("nuts: burnIn عدد صحیح نامنفی است")
        burn = int(burn_f)
        max_depth = 10
        delta_max = 1000.0

        def logp(xv):
            if isinstance(fun, str):
                out = it.call_named(fun, [xv.reshape(-1, 1).copy()], 1)
            else:
                out = it.call_handle(fun, [xv.reshape(-1, 1).copy()], 1)
            arr = mat(out, "خروجی logp", allow_neg_inf=True)
            if arr.size != 1:
                raise EvalError("nuts: logp باید اسکالر برگرداند")
            return float(arr.ravel()[0])

        def grad(xv):
            g = np.empty(d)
            for j in range(d):
                h = 1e-6 * max(1.0, abs(xv[j]))
                xp = xv.copy(); xp[j] += h
                xm = xv.copy(); xm[j] -= h
                g[j] = (logp(xp) - logp(xm)) / (2 * h)
            return g

        def leapfrog(th, r, eps):
            r_half = r + 0.5 * eps * grad(th)
            th_new = th + eps * r_half
            r_new = r_half + 0.5 * eps * grad(th_new)
            return th_new, r_new

        def energy(th, r):
            return -logp(th) + 0.5 * float(r @ r)

        def no_uturn(th_m, r_m, th_p, r_p):
            delta = th_p - th_m
            return float(delta @ r_m) >= 0 and float(delta @ r_p) >= 0

        rng = np.random.default_rng(int(seed))

        def build_tree(th, r, logu, v, depth, h0):
            """One doubling subtree; returns (th-, r-, th+, r+,
            th_candidate, n_valid, continue_flag, alpha_sum,
            n_alpha).  Recursion depth is at most max_depth."""
            if depth == 0:
                th1, r1 = leapfrog(th, r, v * step)
                h1 = energy(th1, r1)
                n_valid = 1 if logu <= -h1 else 0
                cont = 1 if logu < delta_max - h1 else 0
                alpha = min(1.0, np.exp(h0 - h1)) \
                    if np.isfinite(h1) else 0.0
                return th1, r1, th1, r1, th1, n_valid, cont, alpha, 1
            (th_m, r_m, th_p, r_p, th_c, n_c, cont,
             alpha, n_alpha) = build_tree(th, r, logu, v, depth - 1,
                                           h0)
            if cont:
                if v == -1:
                    (th_m, r_m, _, _, th_c2, n_c2, cont2,
                     alpha2, n_alpha2) = build_tree(
                        th_m, r_m, logu, v, depth - 1, h0)
                else:
                    (_, _, th_p, r_p, th_c2, n_c2, cont2,
                     alpha2, n_alpha2) = build_tree(
                        th_p, r_p, logu, v, depth - 1, h0)
                if n_c + n_c2 > 0 and \
                        rng.random() < n_c2 / (n_c + n_c2):
                    th_c = th_c2
                alpha += alpha2
                n_alpha += n_alpha2
                cont = cont2 and no_uturn(th_m, r_m, th_p, r_p)
                n_c = n_c + n_c2
            return (th_m, r_m, th_p, r_p, th_c, n_c, cont,
                    alpha, n_alpha)

        if not np.isfinite(logp(theta)):
            raise EvalError("nuts: logp در نقطهٔ آغاز متناهی نیست")
        samples = np.empty((n_iter, d))
        accept_stats = []
        depths = []
        divergences = 0
        for sweep in range(burn + n_iter):
            r0 = rng.standard_normal(d)
            h0 = energy(theta, r0)
            logu = -h0 + np.log(rng.random())
            th_m = th_p = theta.copy()
            r_m = r_p = r0.copy()
            theta_new = theta.copy()
            n_valid = 1
            cont = True
            depth = 0
            alpha_sum = 0.0
            n_alpha = 0
            while cont and depth <= max_depth:
                v = -1 if rng.random() < 0.5 else 1
                if v == -1:
                    (th_m, r_m, _, _, th_c, n_c, cont_tree,
                     alpha_c, n_alpha_c) = build_tree(
                        th_m, r_m, logu, v, depth, h0)
                else:
                    (_, _, th_p, r_p, th_c, n_c, cont_tree,
                     alpha_c, n_alpha_c) = build_tree(
                        th_p, r_p, logu, v, depth, h0)
                if cont_tree and rng.random() < min(1.0,
                                                    n_c / n_valid):
                    theta_new = th_c
                n_valid += n_c
                alpha_sum += alpha_c
                n_alpha += n_alpha_c
                cont = bool(cont_tree) and no_uturn(th_m, r_m,
                                                    th_p, r_p)
                depth += 1
            if n_alpha and alpha_sum / n_alpha < 1e-3:
                divergences += 1
            theta = theta_new
            if sweep >= burn:
                samples[sweep - burn] = theta
                if n_alpha:
                    accept_stats.append(alpha_sum / n_alpha)
                depths.append(depth - 1)

        row = {
            "mean": samples.mean(axis=0).reshape(1, -1),
            "sd": samples.std(axis=0, ddof=1).reshape(1, -1),
            "acceptStat": num(np.mean(accept_stats)
                              if accept_stats else 0.0),
            "meanDepth": num(np.mean(depths) if depths else 0.0),
            "divergences": num(divergences),
            "stepSize": num(step),
            "nIter": num(n_iter),
            "burnIn": num(burn),
        }
        info = StructArray(list(row), [[row]])
        return multi_out(it, [samples, info])

    help_text = (
        "[samples, info] = nuts(logp, x0, nIter [, seed, stepSize, "
        "burnIn])\n"
        "نمونه‌بردار بدون چرخش (NUTS هافمن و گلمن): مسیر leapfrog "
        "در جهت تصادفی دوبرابر می‌شود تا وقتی که بر خود برگردد و "
        "نقطهٔ بعدی از نقاط معتبر برش در کل مسیر برداشته می‌شود؛ "
        "پس طول مسیر خودتنظیم است و تنها stepSize به کاربر می‌ماند. "
        "info میانگین و انحراف نمونه‌ها، آمارهٔ پذیرش، میانگین "
        "عمق درخت و شمار واگرایی‌هاست.\n"
        "مثال: logp = @(x) -0.5*((x(1)-2)^2/0.25 + (x(2)+1)^2); "
        "[s, info] = nuts(logp, [0; 0], 300, 42, 0.15, 150)")
    return {"nuts": (nuts, help_text, (-1, 2), "آمار و احتمال")}
