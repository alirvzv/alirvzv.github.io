"""Phase 428: changepoint - PELT and binary segmentation.

Exact penalised segmentation (Killick, Fearnhead & Eckley 2012)
minimising sum of segment costs + beta * (#changepoints), with
PELT pruning (valid here with pruning constant K = 0 for these
costs).  Costs: 'mean' sum of squared errors about the segment
mean; 'meanvar' Gaussian cost len*log(SSE/len); 'var' the same
with the mean fixed at the global mean.  Default penalty is
BIC-like: 2*sigma^2*log(n) for 'mean' (sigma from first
differences) and (p+1)*log(n) on the log-cost scale otherwise;
'Penalty' accepts a number or 'AIC'/'BIC'/'MBIC'.  'Method',
'binseg' is greedy binary segmentation with the same penalty.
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

    def changepoint(it, a):
        if not a:
            err("changepoint یک ورودی می‌خواهد: [cps, info] = "
                "changepoint(y)")
        if text_of(a[0]) is not None:
            err("changepoint: y بردار عددی است، نه رشته")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0 or min(arr.shape) != 1:
            err("changepoint: y بردار ناتهی است")
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                err("changepoint: y باید حقیقی باشد")
            arr = arr.real
        y = arr.ravel().astype(float)
        if not np.all(np.isfinite(y)):
            err("changepoint: y باید متناهی باشد")
        n = len(y)
        if n < 10:
            err("changepoint: دست‌کم 10 مشاهده لازم است")
        opts = name_value("changepoint", list(a[1:]),
                          ["Method", "Cost", "Penalty",
                           "MinLength"])
        method = "pelt"
        if "Method" in opts:
            mv = text_of(opts["Method"])
            if mv is None or mv.strip().lower() not in (
                    "pelt", "binseg"):
                err("changepoint: Method یکی از 'pelt' و "
                    "'binseg' است")
            method = mv.strip().lower()
        cost_kind = "mean"
        if "Cost" in opts:
            cv = text_of(opts["Cost"])
            if cv is None or cv.strip().lower() not in (
                    "mean", "meanvar", "var"):
                err("changepoint: Cost یکی از 'mean' و 'meanvar' "
                    "و 'var' است")
            cost_kind = cv.strip().lower()
        minlen = 2
        if "MinLength" in opts:
            try:
                lf = float(scalar(opts["MinLength"]))
            except EvalError:
                err("changepoint: MinLength عدد صحیح مثبت است")
            if lf != int(lf) or lf < 1 or lf > n // 2:
                err("changepoint: MinLength عدد صحیح مثبت و "
                    "کوچک‌تر از نصف طول سری است")
            minlen = int(lf)
        # Penalty.
        sigma2 = float(np.median(np.abs(np.diff(y))) / 0.954) ** 2 \
            if n > 2 else float(y.var())
        p_par = 1 if cost_kind == "mean" else 2

        def penalty_for(kind):
            if cost_kind == "mean":
                base = 2.0 * sigma2
            else:
                base = float(p_par + 1)
            if kind == "aic":
                return 4.0 * sigma2 if cost_kind == "mean" \
                    else 2.0 * (p_par + 1)
            if kind == "mbic":
                return base * 1.5 * math.log(n)
            return base * math.log(n)   # bic

        beta = penalty_for("bic")
        if "Penalty" in opts:
            pv = opts["Penalty"]
            pt = text_of(pv)
            if pt is not None:
                if pt.strip().lower() not in ("aic", "bic",
                                              "mbic"):
                    err("changepoint: Penalty عدد نامنفی یا "
                        "'AIC' و 'BIC' و 'MBIC' است")
                beta = penalty_for(pt.strip().lower())
            else:
                try:
                    beta = float(scalar(pv))
                except EvalError:
                    err("changepoint: Penalty عدد نامنفی یا "
                        "'AIC' و 'BIC' و 'MBIC' است")
                if beta < 0 or not np.isfinite(beta):
                    err("changepoint: Penalty عدد نامنفی است")
        # Prefix sums for O(1) segment costs.  Segment (s, t] in
        # 0-based half-open terms: y[s:t].
        cs = np.concatenate([[0.0], np.cumsum(y)])
        cs2 = np.concatenate([[0.0], np.cumsum(y * y)])
        mu_global = float(y.mean())

        def seg_cost(s, t):
            length = t - s
            if length <= 0:
                return 0.0
            s1 = cs[t] - cs[s]
            s2 = cs2[t] - cs2[s]
            if cost_kind == "var":
                sse = s2 - 2 * mu_global * s1 \
                    + length * mu_global ** 2
            else:
                sse = s2 - s1 * s1 / length
            sse = max(sse, 0.0)
            if cost_kind == "mean":
                return sse
            return length * math.log(max(sse / length, 1e-300))

        if method == "pelt":
            F = np.full(n + 1, np.inf)
            F[0] = -beta
            prev = np.zeros(n + 1, dtype=int)
            candidates = [0]
            for t in range(1, n + 1):
                best_val = np.inf
                best_s = 0
                vals = {}
                for s in candidates:
                    if t - s < minlen:
                        continue
                    if s > 0 and s < minlen:
                        continue
                    v = F[s] + seg_cost(s, t) + beta
                    vals[s] = v
                    if v < best_val:
                        best_val = v
                        best_s = s
                if not np.isfinite(best_val):
                    # Only possible for t < minlen: no valid
                    # segmentation ends here yet.
                    F[t] = np.inf
                    prev[t] = 0
                else:
                    F[t] = best_val
                    prev[t] = best_s
                # PELT pruning: drop s that can never be optimal
                # for any future t (K = 0 for these costs).
                new_candidates = []
                for s in candidates:
                    if s in vals and vals[s] - beta >= F[t]:
                        continue
                    new_candidates.append(s)
                candidates = new_candidates + [t]
            objective = float(F[n])
            cps = []
            t = n
            while t > 0:
                s = int(prev[t])
                if s > 0:
                    cps.append(s)
                t = s
            cps = sorted(cps)
        else:
            cps = []

            def binseg(s, t):
                if t - s < 2 * minlen:
                    return
                base = seg_cost(s, t)
                best_gain = beta
                best_at = None
                for u in range(s + minlen, t - minlen + 1):
                    gain = base - seg_cost(s, u) - seg_cost(u, t)
                    if gain > best_gain:
                        best_gain = gain
                        best_at = u
                if best_at is not None:
                    cps.append(best_at)
                    binseg(s, best_at)
                    binseg(best_at, t)

            binseg(0, n)
            cps = sorted(cps)
            bounds = [0] + cps + [n]
            objective = float(sum(
                seg_cost(bounds[i], bounds[i + 1])
                for i in range(len(bounds) - 1))
                + beta * len(cps))
        bounds = [0] + cps + [n]
        starts = np.array([b + 1 for b in bounds[:-1]], dtype=float)
        ends = np.array(bounds[1:], dtype=float)
        means = np.array([y[bounds[i]:bounds[i + 1]].mean()
                          for i in range(len(bounds) - 1)])
        variances = np.array([y[bounds[i]:bounds[i + 1]].var()
                              for i in range(len(bounds) - 1)])
        info = StructArray(
            ["method", "cost", "penalty", "objective", "nSegments",
             "segStarts", "segEnds", "segMeans", "segVars"],
            [[{"method": method, "cost": cost_kind,
               "penalty": num(beta), "objective": num(objective),
               "nSegments": num(len(bounds) - 1),
               "segStarts": starts.reshape(-1, 1),
               "segEnds": ends.reshape(-1, 1),
               "segMeans": means.reshape(-1, 1),
               "segVars": variances.reshape(-1, 1)}]])
        cps_arr = np.array(cps, dtype=float).reshape(-1, 1) \
            if cps else np.zeros((0, 1))
        return multi_out(it, [cps_arr, info])

    return {"changepoint": (
        changepoint,
        "[cps, info] = changepoint(y, 'Cost', 'mean')\n"
        "تشخیص نقطهٔ تغییر با PELT دقیق (یا 'Method' برابر "
        "'binseg' حریصانه): کمینه‌سازی مجموع هزینهٔ قطعه‌ها "
        "به‌علاوهٔ جریمهٔ هر نقطهٔ تغییر. Cost یکی از 'mean' "
        "(مجموع مربع خطا) و 'meanvar' (هزینهٔ گاوسی میانگین و "
        "واریانس) و 'var' (واریانس با میانگین ثابت سراسری) است؛ "
        "'Penalty' عدد یا 'AIC'/'BIC'/'MBIC' (پیش‌فرض BIC) و "
        "'MinLength' کمینهٔ طول قطعه است. cps اندیس‌های 1-مبنا "
        "پایان قطعه‌ها و info مرز و میانگین و واریانس هر قطعه و "
        "مقدار هدف را دارد.\n"
        "مثال: y = [zeros(50,1); 3*ones(50,1); ones(50,1)] + "
        "0.1*sin((1:150)'); [cps, info] = changepoint(y)",
        (-1, 2), "مالی و اقتصادسنجی")}
