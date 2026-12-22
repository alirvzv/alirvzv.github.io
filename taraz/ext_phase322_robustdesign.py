"""Phase 322: Taguchi robust parameter design (dual response).

taguchi (phase 203) builds orthogonal arrays and S/N ratios;
this analyses a completed crossed-array experiment.  Y(i,:) holds
the noise replicates at control combination i and L(i,j) the level
of control factor j there.  For each combination the mean, the
(replicate) variance and the nominal-the-best S/N
10*log10(mean^2/var) are computed.  Main effects of every factor
on the mean and on log-variance give additive predictions for
every level combination (tested or not), and the recommended
setting minimises the predicted Taguchi loss

    E[(y - target)^2] = Var(y) + (E[y] - target)^2,

so variance reduction and mean-on-target are traded in one
currency instead of by eye.  info also reports the best tested
combination, so extrapolation beyond the array is visible.
"""
import itertools


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def mat(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"robustdesign: {name} باید ماتریس عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"robustdesign: {name} باید ماتریس عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(
                f"robustdesign: {name} ماتریس دوبعدی ناتهی می‌خواهد")
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"robustdesign: {name} مقدار نامتناهی یا NaN دارد")
        return a

    def robustdesign(it, a):
        if len(a) != 3:
            raise EvalError(
                "robustdesign سه ورودی می‌خواهد: [best, info] = "
                "robustdesign(Y, L, target)")
        Y = mat("Y", a[0])
        L = mat("L", a[1])
        target = H["scalar"](a[2])
        if not np.isfinite(target):
            raise EvalError("robustdesign: target عدد متناهی است")
        n, reps = Y.shape
        if reps < 2:
            raise EvalError(
                "robustdesign: Y دست‌کم دو ستون تکرار نویز "
                "می‌خواهد تا واریانس هر ترکیب برآورد شود")
        if L.shape[0] != n:
            raise EvalError(
                "robustdesign: L و Y شمار سطر یکسان می‌خواهند، یک "
                "سطر برای هر ترکیب کنترلی")
        if np.any(L < 1) or np.any(L != np.round(L)):
            raise EvalError(
                "robustdesign: L سطح هر عامل با کد صحیح از 1 است")
        L = L.astype(int)
        k = L.shape[1]
        levels = [sorted(set(L[:, j].tolist())) for j in range(k)]
        combos = 1
        for lv in levels:
            combos *= len(lv)
        if combos > 200000:
            raise EvalError(
                f"robustdesign: {combos} ترکیب سطح برای جست‌وجوی "
                "کامل زیاد است؛ سقف 200000 است")
        mean = Y.mean(axis=1)
        var = Y.var(axis=1)              # population: exact loss split
        if np.any(var <= 0):
            raise EvalError(
                "robustdesign: واریانس تکرارهای یک ترکیب صفر است؛ "
                "نسبت S/N و مدل لگاریتم واریانس تعریف نمی‌شود")
        sn = 10 * np.log10(mean ** 2 / var)
        logvar = np.log(var)
        loss_obs = var + (mean - target) ** 2
        # Additive main-effects models for mean and log-variance.
        grand_m, grand_v = mean.mean(), logvar.mean()
        eff_m, eff_v = [], []
        for j in range(k):
            em, ev = {}, {}
            for lv in levels[j]:
                mask = L[:, j] == lv
                em[lv] = mean[mask].mean() - grand_m
                ev[lv] = logvar[mask].mean() - grand_v
            eff_m.append(em)
            eff_v.append(ev)
        best, best_loss, best_pm, best_pv = None, None, None, None
        for combo in itertools.product(*levels):
            pm = grand_m + sum(eff_m[j][combo[j]] for j in range(k))
            pv = float(np.exp(
                grand_v + sum(eff_v[j][combo[j]] for j in range(k))))
            loss = pv + (pm - target) ** 2
            if best_loss is None or loss < best_loss - 1e-15:
                best, best_loss = combo, loss
                best_pm, best_pv = pm, pv
        best_tested = int(np.argmin(loss_obs))
        info = H["StructArray"](
            ["mean", "var", "sn", "loss", "predMean", "predVar",
             "predLoss", "bestTested", "bestTestedLoss"],
            [[{"mean": mean.reshape(-1, 1),
               "var": var.reshape(-1, 1),
               "sn": sn.reshape(-1, 1),
               "loss": loss_obs.reshape(-1, 1),
               "predMean": np.array([[float(best_pm)]]),
               "predVar": np.array([[float(best_pv)]]),
               "predLoss": np.array([[float(best_loss)]]),
               "bestTested": L[best_tested].astype(float)
               .reshape(1, -1),
               "bestTestedLoss": np.array(
                   [[float(loss_obs[best_tested])]])}]])
        return H["multi_out"](
            it, [np.array([[float(v) for v in best]]), info])

    help_text = (
        "[best, info] = robustdesign(Y, L, target)\n"
        "طراحی پارامتر استوار تاگوچی از آزمایش آرایهٔ متقاطع "
        "تمام‌شده: Y(i,:) تکرارهای نویز در ترکیب کنترلی i و "
        "L(i,j) سطح عامل کنترلی j در آن ترکیب با کد صحیح از 1 "
        "است و target مقدار هدف پاسخ. برای هر ترکیب میانگین، "
        "واریانس تکرارها و نسبت S/N اسمی 10*log10(mean^2/var) "
        "حساب می‌شود؛ سپس اثرهای اصلی هر عامل بر میانگین و بر "
        "لگاریتم واریانس، مدل جمع‌پذیر پیش‌بینی برای همهٔ "
        "ترکیب‌های سطح (آزموده یا نیازموده) می‌سازد و best "
        "ترکیبی است که زیان پیش‌بینی‌شدهٔ تاگوچی "
        "E[(y-target)^2]=Var+(mean-target)^2 را کمینه می‌کند، "
        "پس کاهش واریانس و نشستن میانگین بر هدف با یک ارز سنجیده "
        "می‌شوند. info میانگین و واریانس و S/N و زیان هر ترکیب "
        "آزموده، پیش‌بینی ترکیب برگزیده و بهترین ترکیب آزموده را "
        "دارد تا برون‌یابی از آرایه دیده شود. خروجی تکی همان best "
        "است.\n"
        "مثال: [best, info] = robustdesign("
        "[9 11; 9.5 10.5; 19 21; 19.5 20.5], [1 1; 1 2; 2 1; "
        "2 2], 10)")
    return {"robustdesign": (robustdesign, help_text, (3, 2),
                              "جعبه‌ابزار مهندسی صنایع")}
