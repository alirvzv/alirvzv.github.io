"""Phase 227: Monte Carlo integration with importance sampling.

mcint(f, a, b, ...) estimates integral_a^b f(x) dx from samples of
a proposal density g, as mean(f(X)/g(X)), and reports the standard
error of that mean. Proposals: 'uniform' on [a,b] (plain Monte
Carlo), 'truncnorm' (Normal(Mu, Sigma) truncated to [a,b]; Mu
defaults to the midpoint, Sigma to (b-a)/4), and 'exponential'
(rate Rate, default 1) on [a, Inf). A fixed 'Seed' makes a run
exactly reproducible."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def evaluate(it, f, xs):
        """f at points xs: vectorised first, then point by point."""
        if isinstance(f, str):
            call = lambda arg: it.call_named(f, [arg], 1)
        elif hasattr(f, "params") or hasattr(f, "name"):
            call = lambda arg: it.call_handle(f, [arg], 1)
        else:
            raise EvalError(
                "mcint: f دستگیرهٔ تابع (@f) یا نام تابع است؛ "
                "مثل mcint(@(x) x.^2, 0, 1)")
        def numeric(out):
            a = H["as_array"](out)
            if isinstance(a, str) or a.dtype == object:
                raise EvalError("mcint: خروجی f باید عددی باشد")
            return np.asarray(a, dtype=float)
        if len(xs) > 1:
            try:
                vals = numeric(call(xs.reshape(1, -1)))
                if vals.size == len(xs):
                    return vals.ravel()
            except EvalError:
                pass        # scalar-only integrand: go pointwise
        vals = []
        for x in xs:
            v = numeric(call(np.array([[float(x)]])))
            if v.size != 1:
                raise EvalError(
                    "mcint: f برای هر x باید یک مقدار بدهد")
            vals.append(v.ravel()[0])
        return np.array(vals)

    def mcint(it, a):
        if len(a) < 3:
            raise EvalError(
                "mcint سه ورودی می‌خواهد: [est, se, info] = "
                "mcint(f, a, b, 'N', n, 'Seed', s, 'Proposal', p)")
        from scipy.stats import norm
        f = a[0]
        lo = H["scalar"](a[1]); hi = H["scalar"](a[2])
        if isinstance(lo, complex) or isinstance(hi, complex) or \
                np.isnan(lo) or np.isnan(hi):
            raise EvalError("mcint: حدود انتگرال عدد حقیقی‌اند")
        lo, hi = float(lo), float(hi)
        if not lo < hi:
            raise EvalError("mcint: باید a < b باشد")
        opts = H["name_value"](
            "mcint", list(a[3:]),
            ["N", "Seed", "Proposal", "Mu", "Sigma", "Rate"]) \
            if len(a) > 3 else {}
        n = 10000
        if "N" in opts:
            nv = H["scalar"](opts["N"])
            if nv != int(nv) or not 10 <= nv <= 10_000_000:
                raise EvalError(
                    "mcint: N عدد صحیح میان 10 و 10000000 است")
            n = int(nv)
        seed = None
        if "Seed" in opts:
            sv = H["scalar"](opts["Seed"])
            if sv != int(sv) or sv < 0:
                raise EvalError("mcint: Seed عدد صحیح نامنفی است")
            seed = int(sv)
        proposal = opts.get("Proposal", "uniform")
        if isinstance(proposal, object) and \
                H["text_of"](proposal) is not None:
            proposal = H["text_of"](proposal)
        if not isinstance(proposal, str) or proposal.strip().lower() \
                not in ("uniform", "truncnorm", "exponential"):
            raise EvalError(
                "mcint: Proposal یکی از 'uniform' و 'truncnorm' و "
                "'exponential' است")
        proposal = proposal.strip().lower()
        rng = np.random.default_rng(seed)
        if proposal == "uniform":
            if not (np.isfinite(lo) and np.isfinite(hi)):
                raise EvalError(
                    "mcint: پیشنهاد یکنواخت بازهٔ متناهی می‌خواهد؛ "
                    "برای بازهٔ نامتناهی 'exponential' یا "
                    "'truncnorm' بده")
            xs = rng.uniform(lo, hi, n)
            g = np.full(n, 1.0 / (hi - lo))
        elif proposal == "exponential":
            if not np.isfinite(lo) or not np.isposinf(hi):
                raise EvalError(
                    "mcint: پیشنهاد نمایی برای [a, Inf) است")
            rate = H["scalar"](opts["Rate"]) if "Rate" in opts else 1.0
            if not np.isfinite(rate) or rate <= 0:
                raise EvalError("mcint: Rate عدد مثبت است")
            xs = lo + rng.exponential(1.0 / rate, n)
            g = rate * np.exp(-rate * (xs - lo))
        else:
            if "Mu" in opts:
                mu = H["scalar"](opts["Mu"])
            elif np.isfinite(lo) and np.isfinite(hi):
                mu = (lo + hi) / 2
            elif np.isfinite(lo):
                mu = lo
            elif np.isfinite(hi):
                mu = hi
            else:
                mu = 0.0
            if "Sigma" in opts:
                sigma = H["scalar"](opts["Sigma"])
            elif np.isfinite(lo) and np.isfinite(hi):
                sigma = (hi - lo) / 4
            else:
                sigma = 1.0
            if not np.isfinite(mu):
                raise EvalError("mcint: Mu عدد متناهی است")
            if not np.isfinite(sigma) or sigma <= 0:
                raise EvalError("mcint: Sigma عدد مثبت است")
            plo = norm.cdf((lo - mu) / sigma) if np.isfinite(lo) else 0.0
            phi_ = norm.cdf((hi - mu) / sigma) if np.isfinite(hi) else 1.0
            if phi_ - plo < 1e-12:
                raise EvalError(
                    "mcint: پیشنهاد نرمال تقریباً هیچ جرمی روی بازه "
                    "ندارد؛ Mu و Sigma را به بازه نزدیک کن")
            u = rng.uniform(plo, phi_, n)
            xs = mu + sigma * norm.ppf(u)
            g = norm.pdf((xs - mu) / sigma) / sigma / (phi_ - plo)
        vals = evaluate(it, f, xs)
        if not np.all(np.isfinite(vals)):
            raise EvalError(
                "mcint: f در نقطه‌ای از نمونه مقدار نامتناهی یا "
                "NaN داد")
        contrib = vals / g
        est = float(contrib.mean())
        se = float(contrib.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        w = np.abs(contrib)
        ess = float(w.sum() ** 2 / (w @ w)) if w @ w > 0 else 0.0
        info = H["StructArray"](
            ["n", "proposal", "ess", "ci95"],
            [[{"n": np.array([[float(n)]]),
               "proposal": proposal,
               "ess": np.array([[ess]]),
               "ci95": np.array([[est - 1.96 * se,
                                  est + 1.96 * se]])}]])
        return H["multi_out"](it, [np.array([[est]]),
                                   np.array([[se]]), info])

    help_text = (
        "[est, se, info] = mcint(f, a, b, 'N', n, 'Seed', s, "
        "'Proposal', p, 'Mu', mu, 'Sigma', sg, 'Rate', r)\n"
        "انتگرال مونت‌کارلو با نمونه‌برداری اهمیت: برآورد انتگرال f "
        "از a تا b میانگین f(X)/g(X) روی نمونه‌های چگالی پیشنهاد g "
        "است و se خطای معیار همان میانگین. پیشنهاد 'uniform' "
        "(پیش‌فرض، مونت‌کارلوی ساده روی بازهٔ متناهی)، 'truncnorm' "
        "نرمال بریده روی بازه با Mu و Sigma (پیش‌فرض میانه و "
        "ربع طول بازه) و 'exponential' نمایی با نرخ Rate روی "
        "[a, Inf) است؛ پیشنهادی شبیه شکل f واریانس را کم می‌کند. "
        "N شمار نمونه (پیش‌فرض 10000) و Seed بذر تکرارپذیر است. "
        "info شمار نمونه، نام پیشنهاد، اندازهٔ مؤثر نمونه از روی "
        "سهم‌های |f/g| و بازهٔ اطمینان 95 درصدی را دارد. خروجی "
        "تکی همان est است.\n"
        "مثال: [est, se] = mcint(@(x) x.^2, 0, 1, 'N', 2000, "
        "'Seed', 1)")
    return {"mcint": (mcint, help_text, (-1, 3), "حساب عددی")}
