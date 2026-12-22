"""Phase 404: slice - multivariate slice sampler (Neal, 2003).

Coordinate-wise slice sampling with stepping-out and shrinkage:
for each coordinate a vertical level is drawn under the density,
an interval of the given width is stepped out until both ends lie
outside the slice, and the new coordinate is drawn by shrinkage
until it lands inside.  No tuning beyond the width and no
rejections in the Metropolis sense; works for any log density,
including non-Gaussian shapes with hard boundaries.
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
            raise EvalError(f"slice: {what} ماتریس عددی است") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0 \
                or np.iscomplexobj(a):
            raise EvalError(f"slice: {what} ماتریس عددی حقیقی ناتهی است")
        a = np.asarray(a, dtype=float)
        if allow_neg_inf:
            if np.any(np.isnan(a)) or np.any(a == np.inf):
                raise EvalError(f"slice: {what} نباید NaN یا +Inf باشد")
        elif not np.all(np.isfinite(a)):
            raise EvalError(f"slice: {what} باید متناهی باشد")
        return a

    def scal(v, what):
        a = mat(v, what)
        if a.size != 1:
            raise EvalError(f"slice: {what} اسکالر است")
        return float(a.ravel()[0])

    def slice_sampler(it, a):
        if not 3 <= len(a) <= 6:
            raise EvalError(
                "slice سه تا شش ورودی می‌خواهد: [samples, info] = "
                "slice(logp, x0, nIter [, seed, width, burnIn])")
        fun = a[0]
        if not (isinstance(fun, str)
                or type(fun).__name__ == "FunctionHandle"):
            raise EvalError("slice: logp دستگیرهٔ تابع لگاریتم چگالی "
                            "است، مثل @(x) -0.5*sum(x.^2)")
        x0v = mat(a[1], "x0")
        if min(x0v.shape) != 1:
            raise EvalError("slice: x0 بردار نقطهٔ آغاز است")
        x = x0v.ravel().copy()
        d = len(x)
        n_iter_f = scal(a[2], "nIter")
        if n_iter_f != int(n_iter_f) or not 10 <= n_iter_f <= 200000:
            raise EvalError("slice: nIter عدد صحیح میان 10 و 200000 است")
        n_iter = int(n_iter_f)
        seed = scal(a[3], "seed") if len(a) >= 4 else 0.0
        if seed != int(seed) or seed < 0:
            raise EvalError("slice: seed عدد صحیح نامنفی است")
        width_v = mat(a[4], "width") if len(a) >= 5 else np.array([[1.0]])
        if min(width_v.shape) != 1 or width_v.size not in (1, d):
            raise EvalError("slice: width اسکالر یا بردار به طول x0 است")
        width = np.full(d, float(width_v.ravel()[0])) \
            if width_v.size == 1 else width_v.ravel().astype(float)
        if np.any(width <= 0):
            raise EvalError("slice: width پهنای برش و مثبت است")
        burn_f = scal(a[5], "burnIn") if len(a) >= 6 else 0.0
        if burn_f != int(burn_f) or burn_f < 0:
            raise EvalError("slice: burnIn عدد صحیح نامنفی است")
        burn = int(burn_f)

        def logp(xv):
            if isinstance(fun, str):
                out = it.call_named(fun, [xv.reshape(-1, 1).copy()], 1)
            else:
                out = it.call_handle(fun, [xv.reshape(-1, 1).copy()], 1)
            arr = mat(out, "خروجی logp", allow_neg_inf=True)
            if arr.size != 1:
                raise EvalError("slice: logp باید اسکالر برگرداند")
            return float(arr.ravel()[0])

        cur_lp = logp(x)
        if not np.isfinite(cur_lp):
            raise EvalError("slice: logp در نقطهٔ آغاز متناهی نیست")
        rng = np.random.default_rng(int(seed))
        samples = np.empty((n_iter, d))
        evals = 0
        for sweep in range(burn + n_iter):
            for j in range(d):
                # Vertical level under the current density.
                log_y = cur_lp + np.log(rng.random())
                w = width[j]
                # Randomly positioned interval, stepped out to
                # cover the slice (at most 100 expansions a side).
                left = x[j] - w * rng.random()
                right = left + w
                for _ in range(100):
                    probe = x.copy(); probe[j] = left
                    evals += 1
                    if logp(probe) <= log_y:
                        break
                    left -= w
                for _ in range(100):
                    probe = x.copy(); probe[j] = right
                    evals += 1
                    if logp(probe) <= log_y:
                        break
                    right += w
                # Shrinkage: draw uniformly, shrink the side that
                # misses until a point inside the slice is found.
                for _ in range(1000):
                    cand = left + (right - left) * rng.random()
                    probe = x.copy(); probe[j] = cand
                    cand_lp = logp(probe)
                    evals += 1
                    if cand_lp > log_y:
                        x = probe
                        cur_lp = cand_lp
                        break
                    if cand < x[j]:
                        left = cand
                    else:
                        right = cand
                else:
                    raise EvalError(
                        "slice: برش پس از 1000 کوشش بسته نشد؛ width "
                        "را کوچک‌تر بگیرید")
            if sweep >= burn:
                samples[sweep - burn] = x

        row = {
            "mean": samples.mean(axis=0).reshape(1, -1),
            "sd": samples.std(axis=0, ddof=1).reshape(1, -1),
            "width": width.reshape(1, -1),
            "logpEvals": num(evals),
            "nIter": num(n_iter),
            "burnIn": num(burn),
        }
        info = StructArray(list(row), [[row]])
        return multi_out(it, [samples, info])

    help_text = (
        "[samples, info] = slice(logp, x0, nIter [, seed, width, "
        "burnIn])\n"
        "برش‌نمونه‌برداری مختصات‌به‌مختصات نیل: برای هر مختصات سطحی "
        "زیر چگالی کشیده می‌شود، بازه‌ای به پهنای width گام‌به‌گام "
        "گسترده می‌شود تا برش را بپوشاند و نقطهٔ تازه با جمع‌شدن "
        "بازه از درون برش برداشته می‌شود. width اسکالر یا بردار "
        "هم‌طول x0 است و مقیاس تقریبی هر مختصات را می‌گوید. برای "
        "چگالی‌های غیرگاوسی و مرزدار نیز کار می‌کند و رد متروپلیس "
        "ندارد.\n"
        "مثال: logp = @(x) -0.5*((x(1)-1)^2 + (x(2)+2)^2/4); "
        "[s, info] = slice(logp, [0; 0], 1000, 42, 1, 250)")
    return {"slice": (slice_sampler, help_text, (-1, 2),
                      "آمار و احتمال")}
