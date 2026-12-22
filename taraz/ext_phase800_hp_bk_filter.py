"""Phase 800: Hodrick-Prescott and Baxter-King filters.

[trend, cycle, stats] = hpfilter(y[, lambda])
    Trend minimises sum (y-trend)^2 + lambda sum (second difference
    of trend)^2; solved as the sparse banded system
    (I + lambda D'D) trend = y.  lambda defaults to 1600 (quarterly;
    100 annual, 14400 monthly).  stats: lambda, cycle sd.

[cycle, stats] = bkfilter(y[, pl, pu, K])
    Baxter-King band-pass keeping cycles with periods in [pl, pu]
    (defaults 6 and 32 quarters), truncated at K leads/lags
    (default 12) with weights adjusted to sum to zero.  cycle is
    full length with NaN in the first and last K entries, where the
    filter cannot reach.  stats: weights, K, cycle sd (interior).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def vec(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی ناتهی باشد")
        if np.iscomplexobj(a):
            raise EvalError(f"{name}: داده باید حقیقی باشد")
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: دادهٔ گمشده یا نامتناهی پذیرفته نیست")
        if min(a.shape) != 1:
            raise EvalError(f"{name}: y بردار سری زمانی است")
        return a.ravel()

    def hpfilter(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError("hpfilter یک یا دو ورودی می‌خواهد: "
                            "[trend, cycle, stats] = hpfilter(y, lambda)")
        y = vec("hpfilter", a[0])
        n = len(y)
        if n < 3:
            raise EvalError("hpfilter: دست‌کم سه مشاهده لازم است")
        lam = 1600.0
        if len(a) >= 2 and np.asarray(a[1]).size:
            lam = float(H["scalar"](a[1]))
        if not np.isfinite(lam) or lam < 0:
            raise EvalError("hpfilter: lambda نامنفی و متناهی است")
        if lam == 0:
            trend = y.copy()
        else:
            from scipy import sparse
            from scipy.sparse.linalg import spsolve
            D = sparse.diags(
                [np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)],
                [0, 1, 2], shape=(n - 2, n), format="csc")
            A = sparse.eye(n, format="csc") + lam * (D.T @ D)
            trend = spsolve(A, y)
            if not np.all(np.isfinite(trend)):
                raise EvalError("hpfilter: حل دستگاه روند ناکام ماند")
        cycle = y - trend
        stats = StructArray(
            ["lambda", "cyclesd"],
            [[{"lambda": np.array([[lam]]),
               "cyclesd": np.array([[float(np.std(cycle))]])}]])
        return multi_out(it, [trend.reshape(-1, 1),
                              cycle.reshape(-1, 1), stats])

    def bkfilter(it, a):
        if not 1 <= len(a) <= 4:
            raise EvalError("bkfilter یک تا چهار ورودی می‌خواهد: "
                            "[cycle, stats] = bkfilter(y, pl, pu, K)")
        y = vec("bkfilter", a[0])
        n = len(y)
        vals = [6.0, 32.0, 12]
        for i, v in enumerate(a[1:]):
            if np.asarray(v).size:
                vals[i] = float(H["scalar"](v))
        pl, pu, K = vals
        if not (np.isfinite(pl) and np.isfinite(pu)) or \
                not 2 <= pl < pu:
            raise EvalError("bkfilter: دوره‌های گذر باید 2 <= pl < pu "
                            "باشند")
        if K != int(K) or K < 1:
            raise EvalError("bkfilter: K شمار پیش‌رو/پس‌رو و عدد "
                            "صحیح مثبت است")
        K = int(K)
        if n <= 2 * K:
            raise EvalError(f"bkfilter: سری ({n}) از 2K ({2 * K}) "
                            "بلندتر نیست؛ K کوچک‌تر لازم است")
        # ideal band-pass weights, then zero-sum adjustment
        w_lo = 2 * np.pi / pu
        w_hi = 2 * np.pi / pl
        j = np.arange(-K, K + 1)
        b = np.empty(2 * K + 1)
        nz = j != 0
        b[nz] = (np.sin(w_hi * j[nz]) - np.sin(w_lo * j[nz])) \
            / (np.pi * j[nz])
        b[~nz] = (w_hi - w_lo) / np.pi
        w = b - np.sum(b) / (2 * K + 1)
        interior = np.convolve(y, w[::-1], mode="valid")
        cycle = np.full(n, np.nan)
        cycle[K:n - K] = interior
        stats = StructArray(
            ["weights", "K", "cyclesd"],
            [[{"weights": w.reshape(-1, 1),
               "K": np.array([[float(K)]]),
               "cyclesd": np.array([[float(np.std(interior))]])}]])
        return multi_out(it, [cycle.reshape(-1, 1), stats])

    return {
        "hpfilter": (hpfilter,
                     "[trend, cycle, stats] = hpfilter(y, lambda)\n"
                     "فیلتر هودریک–پرسکات: روند مجموع مربعات انحراف "
                     "از y به‌علاوهٔ lambda برابر مجموع مربعات تفاضل "
                     "دوم روند را کمینه می‌کند و از دستگاه تنک "
                     "(I+lambda*D'*D)*trend=y حل می‌شود. lambda "
                     "پیش‌فرض ۱۶۰۰ است (فصلی؛ سالانه ۱۰۰ و ماهانه "
                     "۱۴۴۰۰). stats مقدار lambda و انحراف معیار چرخه "
                     "را دارد؛ برای سری خطی چرخه دقیقاً صفر است.\n"
                     "مثال: [trend, cycle, stats] = hpfilter("
                     "cumsum(sin((1:60)')), 1600)",
                     (2, 3), "مالی و اقتصادسنجی"),
        "bkfilter": (bkfilter,
                     "[cycle, stats] = bkfilter(y, pl, pu, K)\n"
                     "فیلتر میان‌گذر بکستر–کینگ: چرخه‌هایی با دورهٔ "
                     "میان pl و pu (پیش‌فرض ۶ تا ۳۲ فصل) را نگه "
                     "می‌دارد؛ وزن‌های ایده‌آل در K پیش‌رو و پس‌رو "
                     "(پیش‌فرض ۱۲) بریده و مجموعشان صفر می‌شود، پس "
                     "روند خطی حذف می‌گردد. cycle هم‌طول y است و K "
                     "عضو نخست و واپسین NaN‌اند، آنجا که فیلتر "
                     "نمی‌رسد. stats وزن‌ها و K و انحراف معیار چرخه "
                     "را دارد.\n"
                     "مثال: [cycle, stats] = bkfilter(sin(2*pi*(1:80)'"
                     "/16) + 0.01*(1:80)', 6, 32, 12)",
                     (4, 2), "مالی و اقتصادسنجی"),
    }
