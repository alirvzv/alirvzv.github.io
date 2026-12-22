"""Phase 848: trueskill -- TrueSkill 1v1 Bayesian skill rating.

Herbrich-Minka-Graepel TrueSkill for two-player games with
Gaussian skills N(mu, sigma^2), performance noise beta and
dynamics tau (sigma grows by tau before each match).  Matches
[i j outcome] with outcome 1 (i wins), -1 (j wins) or 0 (draw
within drawMargin of performance).  Updates use the exact
truncated-Gaussian moment formulas v and w; info carries the
new sigmas, conservative skill mu-3*sigma and the pairwise win
probability Phi((mui-muj)/sqrt(2*beta^2+sigmai^2+sigmaj^2)).
Defaults are the Xbox Live values mu=25, sigma=25/3, beta=25/6,
tau=25/300 when scalars are passed for mu0/sigma0.
"""
import math


def _phi(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _Phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec_or_scalar(v, name, n):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"trueskill: {name} عددی است") from None
        if arr.size == 1:
            return [float(arr.ravel()[0])] * n
        if min(arr.shape) != 1 or arr.size != n:
            raise EvalError(f"trueskill: {name} اسکالر یا بردار "
                            f"{n} عضوی است")
        return [float(x) for x in arr.ravel()]

    def scalar_arg(v, name, lo, hi, inclusive_lo=True):
        try:
            x = float(H["scalar"](v))
        except Exception:
            raise EvalError(f"trueskill: {name} عدد اسکالر است") \
                from None
        ok = lo <= x <= hi if inclusive_lo else lo < x <= hi
        if not ok or not math.isfinite(x):
            raise EvalError(f"trueskill: {name} در بازهٔ مجاز "
                            "نیست")
        return x

    def trueskill(it, a):
        if not 3 <= len(a) <= 6:
            raise EvalError(
                "trueskill سه تا شش ورودی می‌خواهد: "
                "[mu, info] = trueskill(mu0, sigma0, matches, "
                "beta, tau, drawMargin) که matches سطرهای "
                "[i j outcome] است")
        # n is inferred from matches when mu0 is scalar.
        try:
            m = np.asarray(H["as_array"](a[2]), dtype=float)
        except Exception:
            raise EvalError("trueskill: matches ماتریس عددی است") \
                from None
        if m.ndim != 2 or m.shape[1] != 3 or m.shape[0] == 0:
            raise EvalError("trueskill: matches ماتریس Mx3 با "
                            "سطرهای [i j outcome] است")
        if m.shape[0] > 1000000:
            raise EvalError("trueskill: بیش از یک میلیون مسابقه "
                            "پذیرفته نمی‌شود")
        try:
            mu_arr = np.asarray(H["as_array"](a[0]), dtype=float)
        except Exception:
            raise EvalError("trueskill: mu0 عددی است") from None
        if mu_arr.size > 1:
            n = mu_arr.size
        else:
            idx = m[:, :2]
            if np.any(idx != np.round(idx)) or idx.min() < 1:
                raise EvalError("trueskill: اندیس بازیکنان عدد "
                                "صحیح مثبت است")
            n = int(idx.max())
        if n < 2 or n > 10000:
            raise EvalError("trueskill: شمار بازیکنان میان ۲ و "
                            "۱۰۰۰۰ است")
        mu = vec_or_scalar(a[0], "mu0", n)
        sigma = vec_or_scalar(a[1], "sigma0", n)
        if any(not math.isfinite(x) for x in mu):
            raise EvalError("trueskill: mu متناهی است")
        if any(s <= 0 or not math.isfinite(s) for s in sigma):
            raise EvalError("trueskill: هر sigma مثبت است")
        beta = scalar_arg(a[3], "beta", 0, 1e6, False) \
            if len(a) > 3 else 25.0 / 6.0
        tau = scalar_arg(a[4], "tau", 0, 1e6) \
            if len(a) > 4 else 25.0 / 300.0
        margin = scalar_arg(a[5], "drawMargin", 0, 1e6) \
            if len(a) > 5 else 0.0
        games = [0] * n
        history_mu = [list(mu)]
        for row in m:
            i, j, outcome = float(row[0]), float(row[1]), float(row[2])
            if i != int(i) or j != int(j) or not 1 <= i <= n \
                    or not 1 <= j <= n or i == j:
                raise EvalError(
                    "trueskill: اندیس بازیکنان عدد صحیح میان ۱ و "
                    "شمار بازیکنان و i نابرابر j است")
            if outcome not in (-1.0, 0.0, 1.0):
                raise EvalError("trueskill: outcome یکی از ۱ (برد "
                                "i)، ۰ (مساوی) و -۱ (برد j) است")
            i, j = int(i) - 1, int(j) - 1
            if outcome == -1.0:
                i, j = j, i
                outcome = 1.0
            si = math.sqrt(sigma[i] ** 2 + tau ** 2)
            sj = math.sqrt(sigma[j] ** 2 + tau ** 2)
            c = math.sqrt(2.0 * beta ** 2 + si ** 2 + sj ** 2)
            t = (mu[i] - mu[j]) / c
            e = margin / c
            if outcome == 1.0:
                denom = max(_Phi(t - e), 1e-300)
                v = _phi(t - e) / denom
                w = v * (v + t - e)
                mu[i] += si ** 2 / c * v
                mu[j] -= sj ** 2 / c * v
            else:
                denom = max(_Phi(e - t) - _Phi(-e - t), 1e-300)
                v = (_phi(-e - t) - _phi(e - t)) / denom
                w = v * v + ((e - t) * _phi(e - t)
                             - (-e - t) * _phi(-e - t)) / denom
                mu[i] += si ** 2 / c * v
                mu[j] -= sj ** 2 / c * v
            w = min(max(w, 0.0), 0.999999)
            sigma[i] = si * math.sqrt(max(1.0 - si ** 2 / c ** 2 * w,
                                          1e-12))
            sigma[j] = sj * math.sqrt(max(1.0 - sj ** 2 / c ** 2 * w,
                                          1e-12))
            games[i] += 1
            games[j] += 1
            history_mu.append(list(mu))
        winprob = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                den = math.sqrt(2 * beta ** 2 + sigma[i] ** 2
                                + sigma[j] ** 2)
                winprob[i, j] = _Phi((mu[i] - mu[j]) / den)
        fields = ["mu", "sigma", "conservativeSkill", "winProb",
                  "historyMu", "gamesPlayed", "beta", "tau",
                  "drawMargin"]
        info = StructArray(fields, [[{
            "mu": np.array([mu], dtype=float),
            "sigma": np.array([sigma], dtype=float),
            "conservativeSkill": np.array(
                [[mu[k] - 3 * sigma[k] for k in range(n)]],
                dtype=float),
            "winProb": winprob,
            "historyMu": np.array(history_mu, dtype=float),
            "gamesPlayed": np.array([games], dtype=float),
            "beta": num(beta),
            "tau": num(tau),
            "drawMargin": num(margin),
        }]])
        return multi_out(it, [np.array([mu], dtype=float), info])

    return {"trueskill": (
        trueskill,
        "[mu, info] = trueskill(mu0, sigma0, matches, beta, tau, "
        "drawMargin)\n"
        "رتبه‌بندی بیزی TrueSkill برای بازی دونفره: مهارت هر "
        "بازیکن گاوسی N(mu, sigma^2) است، beta نویز عملکرد و tau "
        "پویایی مهارت است که پیش از هر مسابقه به sigma افزوده "
        "می‌شود. matches سطرهای [i j outcome] است با outcome "
        "برابر ۱ (برد i)، ۰ (مساوی در حاشیهٔ drawMargin) یا -۱ "
        "(برد j)؛ به‌روزرسانی با فرمول‌های دقیق گشتاور گاوسی "
        "بریده انجام می‌شود. mu0 و sigma0 اسکالر یا بردارند و "
        "پیش‌فرض‌های beta و tau مقادیر Xbox Live یعنی 25/6 و "
        "25/300 هستند. info سیگماهای تازه، مهارت محافظه‌کارانهٔ "
        "mu-3*sigma و ماتریس احتمال برد هر زوج را می‌دهد.\n"
        "مثال: [mu, info] = trueskill(25, 25/3, [1 2 1; 1 3 1; "
        "2 3 0])",
        (-1, 2), "ورزش و بازی")}
