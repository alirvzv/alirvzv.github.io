"""Phase 298: metropolis - random-walk Metropolis MCMC.

Replacement topic: the requested name 'bootstrp' already exists in
mr.BUILTINS.  Samples from any user-supplied log-posterior (function
handle of a row vector) with a Gaussian random-walk proposal,
burn-in and thinning, and reports posterior mean/sd/quantiles,
acceptance rate, effective sample size (initial-positive-sequence
autocorrelation estimate) and Monte Carlo standard error.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    scalar = H["scalar"]
    StructArray = H["StructArray"]

    def err(msg):
        raise EvalError(msg)

    def num(x):
        return np.array([[float(x)]])

    def metropolis(it, a):
        if len(a) < 4:
            err("metropolis چهار ورودی می‌خواهد: [samples, "
                "acceptRate, info] = metropolis(logpost, x0, "
                "proposal, n)")
        f = a[0]
        if isinstance(f, str):
            call = lambda arg: it.call_named(f, [arg], 1)
        elif hasattr(f, "params") or hasattr(f, "name"):
            call = lambda arg: it.call_handle(f, [arg], 1)
        else:
            err("metropolis: logpost دستگیرهٔ تابع است؛ مانند "
                "@(x) -0.5*(x(1)^2 + x(2)^2)")
        # x0: scalar or vector.
        if text_of(a[1]) is not None:
            err("metropolis: x0 بردار آغازین عددی است")
        x0a = as_array(a[1])
        if not isinstance(x0a, np.ndarray) or x0a.size == 0 \
                or min(x0a.shape) != 1:
            err("metropolis: x0 بردار ناتهی است")
        if np.iscomplexobj(x0a):
            if np.any(x0a.imag != 0):
                err("metropolis: x0 باید حقیقی باشد")
            x0a = x0a.real
        theta = x0a.ravel().astype(float)
        if not np.all(np.isfinite(theta)):
            err("metropolis: x0 باید متناهی باشد")
        d = len(theta)
        # proposal: scalar scale, per-dimension scales, or covariance.
        if text_of(a[2]) is not None:
            err("metropolis: proposal مقیاس یا کوواریانس عددی است")
        pa = as_array(a[2])
        if not isinstance(pa, np.ndarray) or pa.size == 0:
            err("metropolis: proposal مقیاس اسکالر، بردار مقیاس یا "
                "ماتریس کوواریانس پیشنهاد است")
        if np.iscomplexobj(pa):
            if np.any(pa.imag != 0):
                err("metropolis: proposal باید حقیقی باشد")
            pa = pa.real
        pa = pa.astype(float)
        if pa.size == 1:
            if pa.item() <= 0:
                err("metropolis: مقیاس پیشنهاد باید مثبت باشد")
            prop_cov = np.eye(d) * pa.item() ** 2
        elif min(pa.shape) == 1 and pa.size == d:
            scales = pa.ravel()
            if np.any(scales <= 0):
                err("metropolis: مقیاس‌های پیشنهاد مثبت‌اند")
            prop_cov = np.diag(scales ** 2)
        elif pa.shape == (d, d):
            if not np.allclose(pa, pa.T, atol=1e-10):
                err("metropolis: کوواریانس پیشنهاد متقارن است")
            prop_cov = (pa + pa.T) / 2
        else:
            err("metropolis: proposal یا اسکالر است یا بردار طول d "
                "یا ماتریس d در d")
        try:
            chol = np.linalg.cholesky(prop_cov)
        except np.linalg.LinAlgError:
            err("metropolis: کوواریانس پیشنهاد معین مثبت نیست")
        try:
            nf = float(scalar(a[3]))
        except EvalError:
            err("metropolis: n شمار نمونه‌ها، عدد صحیح مثبت است")
        if nf != int(nf) or nf < 100:
            err("metropolis: n عدد صحیح دست‌کم 100 است")
        n = int(nf)
        opts = name_value("metropolis", list(a[4:]),
                          ["BurnIn", "Thin", "Seed"])
        burn, thin, seed = n // 10, 1, 0
        for key in ("BurnIn", "Thin", "Seed"):
            if key in opts:
                try:
                    v = float(scalar(opts[key]))
                except EvalError:
                    err(f"metropolis: {key} عدد صحیح است")
                if v != int(v):
                    err(f"metropolis: {key} عدد صحیح است")
                if key == "BurnIn":
                    if v < 0:
                        err("metropolis: BurnIn نامنفی است")
                    burn = int(v)
                elif key == "Thin":
                    if v < 1:
                        err("metropolis: Thin دست‌کم 1 است")
                    thin = int(v)
                else:
                    seed = int(v)

        def logpost(th):
            out = call(th.reshape(1, -1))
            arr = as_array(out)
            if isinstance(arr, str) or not isinstance(
                    arr, np.ndarray) or arr.size != 1:
                err("metropolis: logpost برای هر theta باید یک "
                    "عدد برگرداند")
            v = arr.item()
            if isinstance(v, complex):
                if v.imag != 0:
                    err("metropolis: logpost باید حقیقی باشد")
                v = v.real
            return float(v)

        lp = logpost(theta)
        if not np.isfinite(lp):
            err("metropolis: logpost در x0 متناهی نیست؛ نقطهٔ "
                "آغازین را درون تکیه‌گاه پسین برگزینید")
        rng = np.random.default_rng(seed)
        total = burn + n * thin
        samples = np.zeros((n, d))
        logpost_trace = np.zeros(n)
        accepted = 0
        kept = 0
        for step in range(total):
            prop = theta + chol @ rng.standard_normal(d)
            lp_prop = logpost(prop)
            if np.isfinite(lp_prop) and math.log(
                    max(rng.random(), 1e-300)) < lp_prop - lp:
                theta, lp = prop, lp_prop
                accepted += 1
            if step >= burn and (step - burn) % thin == 0:
                samples[kept] = theta
                logpost_trace[kept] = lp
                kept += 1
        accept_rate = accepted / total
        mean = samples.mean(axis=0)
        sd = samples.std(axis=0, ddof=1)
        quantiles = np.quantile(samples, [0.025, 0.5, 0.975], axis=0)
        # ESS per dimension: Geyer initial positive sequence on the
        # autocorrelation of the kept chain.
        ess = np.zeros(d)
        for j in range(d):
            xc = samples[:, j] - mean[j]
            var = np.dot(xc, xc) / n
            if var <= 0:
                ess[j] = float(n)
                continue
            # FFT autocorrelation.
            fft = np.fft.rfft(xc, n=2 * n)
            acov = np.fft.irfft(fft * np.conj(fft))[:n].real / n
            rho = acov / acov[0]
            tau = 1.0
            lag = 1
            while lag + 1 < n:
                pair = rho[lag] + rho[lag + 1]
                if pair < 0:
                    break
                tau += 2.0 * pair
                lag += 2
            ess[j] = n / max(tau, 1.0 / n)
        mcse = sd / np.sqrt(np.maximum(ess, 1.0))
        info = StructArray(
            ["mean", "sd", "quantiles", "ess", "mcse",
             "logpostTrace", "burnIn", "thin", "seed"],
            [[{
                "mean": mean.reshape(1, -1),
                "sd": sd.reshape(1, -1),
                "quantiles": quantiles,
                "ess": ess.reshape(1, -1),
                "mcse": mcse.reshape(1, -1),
                "logpostTrace": logpost_trace.reshape(-1, 1),
                "burnIn": num(burn), "thin": num(thin),
                "seed": num(seed),
            }]])
        return multi_out(it, [samples, num(accept_rate), info])

    return {"metropolis": (
        metropolis,
        "[samples, acceptRate, info] = metropolis(logpost, x0, "
        "proposal, n, 'BurnIn', b, 'Thin', t, 'Seed', s)\n"
        "نمونه‌گیری MCMC متروپلیس با گام تصادفی گاوسی از پسینی که "
        "لگاریتمش logpost (دستگیرهٔ تابع بردار سطری theta) است: "
        "proposal مقیاس اسکالر، بردار مقیاس هر بُعد، یا کوواریانس "
        "پیشنهاد است و n نمونه پس از BurnIn (پیش‌فرض n/10) و "
        "تنک‌سازی Thin نگه داشته می‌شود. info دارای mean و sd و "
        "quantiles و ess (حجم نمونهٔ مؤثر) و mcse است. نرخ پذیرش "
        "نزدیک 0.23 در ابعاد بالا و 0.44 در یک بُعد بهینه است.\n"
        "مثال: [samples, acc, info] = metropolis(@(x) -0.5*(x(1)^2 "
        "+ x(2)^2), [0 0], 1.5, 2000, 'Seed', 1)",
        (-1, 3), "آمار و احتمال")}
