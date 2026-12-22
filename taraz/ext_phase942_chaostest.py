"""Phase 942: chaos / fault-injection testing (chaostest).

chaostest(f, X, ...) measures how a system f degrades when its
inputs are corrupted.  Baseline outputs f(x) for the rows of X
are compared, over seeded trials, against outputs under injected
faults: 'noise' (Gaussian, Sigma), 'dropout' (coordinates zeroed
with probability Prob), 'spike' (coordinates multiplied by
Factor), 'nan' (coordinates set NaN), 'bias' (constant Bias
added), 'scale' (whole input multiplied by Factor), 'stuck'
(each coordinate frozen at its first-row value) and 'delay'
(inputs lag one row).  A trial fails when any row's scaled
output deviation ||y'-y||/(1+||y||) exceeds Tol or f throws;
ok requires every fault's failure rate to stay within
'MaxFailRate'.
"""
import math

_FAULTS = ("noise", "dropout", "spike", "nan", "bias", "scale",
           "stuck", "delay")


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    ERRORS = (EvalError, IndexError, ZeroDivisionError,
              OverflowError, ValueError, TypeError, KeyError)

    def num(x):
        return np.array([[float(x)]])

    def opt_num(opts, key, default, lo, hi, integer=False):
        if key not in opts:
            return default
        arr = H["as_array"](opts[key])
        if np.iscomplexobj(arr) or arr.size != 1:
            raise EvalError(f"chaostest: {key} عدد است")
        v = float(arr.ravel()[0])
        if not np.isfinite(v) or not lo <= v <= hi \
                or (integer and v != int(v)):
            raise EvalError(
                f"chaostest: {key} میان {lo} و {hi} است")
        return int(v) if integer else v

    def chaostest(it, a):
        if len(a) < 2:
            raise EvalError(
                "chaostest دو ورودی می‌خواهد: [ok, info] = "
                "chaostest(f, X, 'Faults', {...}, 'Trials', k, "
                "'Seed', s, 'Tol', t)")
        f = a[0]
        if not isinstance(f, str) and not (
                hasattr(f, "params") or hasattr(f, "name")):
            raise EvalError(
                "chaostest: f دستگیرهٔ تابع (@f) یا نام تابع است")
        if H["text_of"](a[1]) is not None:
            raise EvalError("chaostest: X ماتریس عددی است")
        X = H["as_array"](a[1])
        if np.iscomplexobj(X):
            raise EvalError("chaostest: X مختلط نیست")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.size == 0:
            raise EvalError(
                "chaostest: X ماتریس ناتهی است (هر سطر یک ورودی)")
        if not np.all(np.isfinite(X)):
            raise EvalError("chaostest: X متناهی است")
        opts = H["name_value"](
            "chaostest", list(a[2:]),
            ["Faults", "Trials", "Seed", "Tol", "MaxFailRate",
             "Sigma", "Prob", "Factor", "Bias"]) \
            if len(a) > 2 else {}
        faults = ["noise", "dropout", "spike"]
        if "Faults" in opts:
            if not isinstance(opts["Faults"], CellArray):
                raise EvalError(
                    "chaostest: Faults آرایهٔ سلولی نام خطاهاست")
            faults = []
            for row in opts["Faults"].data:
                for cell in row:
                    text = H["text_of"](cell)
                    if text is None or text.strip().lower() \
                            not in _FAULTS:
                        raise EvalError(
                            "chaostest: خطاها از این فهرست‌اند: "
                            + " و ".join(_FAULTS))
                    faults.append(text.strip().lower())
            if not faults:
                raise EvalError(
                    "chaostest: دست‌کم یک خطا نام برده شود")
        trials = opt_num(opts, "Trials", 20, 1, 10000,
                         integer=True)
        seed = opt_num(opts, "Seed", 1, 0, 2 ** 31 - 1,
                       integer=True)
        tol = opt_num(opts, "Tol", 0.1, 0, 1e100)
        max_fail_rate = opt_num(opts, "MaxFailRate", 0, 0, 1)
        sigma = opt_num(opts, "Sigma", 0.1, 0, 1e100)
        prob = opt_num(opts, "Prob", 0.1, 0, 1)
        factor = opt_num(opts, "Factor", 10, -1e100, 1e100)
        bias = opt_num(opts, "Bias", 1, -1e100, 1e100)
        n_rows = X.shape[0]
        if n_rows * (1 + trials * len(faults)) > 200000:
            raise EvalError(
                "chaostest: شمار کل اجراها بیش از اندازه است؛ "
                "Trials یا سطرها را کم کن")

        def evaluate(row):
            try:
                if isinstance(f, str):
                    out = it.call_named(
                        f, [row.reshape(1, -1)], 1)
                else:
                    out = it.call_handle(
                        f, [row.reshape(1, -1)], 1)
            except ERRORS:
                return None
            if H["text_of"](out) is not None:
                raise EvalError(
                    "chaostest: خروجی f بردار عددی است")
            arr = H["as_array"](out)
            if np.iscomplexobj(arr):
                if np.any(arr.imag != 0):
                    raise EvalError(
                        "chaostest: خروجی f مختلط نیست")
                arr = arr.real
            arr = np.asarray(arr, dtype=float)
            if arr.ndim != 2 or arr.size == 0:
                raise EvalError(
                    "chaostest: خروجی f بردار عددی ناتهی است")
            return arr.ravel()

        baseline = []
        width = None
        for i, row in enumerate(X):
            out = evaluate(row)
            if out is None:
                raise EvalError(
                    f"chaostest: f روی ورودی پایهٔ سطر {i + 1} "
                    "خطا داد؛ سامانه پیش از آشوب شکسته است")
            if width is None:
                width = out.size
            elif out.size != width:
                raise EvalError(
                    "chaostest: پهنای خروجی f ثابت است")
            baseline.append(out)
        baseline = np.array(baseline)

        def deviation(y, base):
            if y is None or y.size != base.size:
                return math.inf
            diff = y - base
            both_nan = np.isnan(y) & np.isnan(base)
            if np.any(~both_nan & ~np.isfinite(diff)):
                return math.inf
            diff = np.where(both_nan, 0.0, diff)
            return float(np.linalg.norm(diff)
                         / (1 + np.linalg.norm(base)))

        def corrupt(fault, rng):
            if fault == "noise":
                return X + rng.normal(0, sigma, X.shape)
            if fault == "dropout":
                mask = rng.random(X.shape) < prob
                return np.where(mask, 0.0, X)
            if fault == "spike":
                mask = rng.random(X.shape) < prob
                return np.where(mask, X * factor, X)
            if fault == "nan":
                mask = rng.random(X.shape) < prob
                return np.where(mask, np.nan, X)
            if fault == "bias":
                return X + bias
            if fault == "scale":
                return X * factor
            if fault == "stuck":
                return np.tile(X[0], (n_rows, 1))
            if fault == "delay":
                return np.vstack([X[0], X[:-1]])
            raise EvalError("chaostest: خطای داخلی ناشناخته")

        rng = np.random.default_rng(seed)
        fail_rates, mean_devs, max_devs = [], [], []
        for fault in faults:
            fails = 0
            dev_sum = 0.0
            dev_count = 0
            dev_max = 0.0
            for _ in range(trials):
                corrupted = corrupt(fault, rng)
                trial_failed = False
                for i, row in enumerate(corrupted):
                    dev = deviation(evaluate(row), baseline[i])
                    dev_sum += dev
                    dev_count += 1
                    dev_max = max(dev_max, dev)
                    if dev > tol:
                        trial_failed = True
                if trial_failed:
                    fails += 1
            fail_rates.append(fails / trials)
            mean_devs.append(dev_sum / dev_count)
            max_devs.append(dev_max)
        worst_rate = max(fail_rates) if fail_rates else 0.0
        ok = worst_rate <= max_fail_rate
        fields = ["faultNames", "failRates", "meanDev",
                  "maxDev", "worstFailRate", "nTrials",
                  "baseline", "tol", "seed"]
        row = {
            "faultNames": CellArray([faults]),
            "failRates": np.array([fail_rates]),
            "meanDev": np.array([mean_devs]),
            "maxDev": np.array([max_devs]),
            "worstFailRate": num(worst_rate),
            "nTrials": num(trials),
            "baseline": baseline,
            "tol": num(tol),
            "seed": num(seed),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [H["logical_scalar"](ok), info])

    help_text = (
        "[ok, info] = chaostest(f, X, 'Faults', {...}, 'Trials', "
        "k, 'Seed', s, 'Tol', t, 'MaxFailRate', r, 'Sigma', sg, "
        "'Prob', p, 'Factor', fc, 'Bias', b)\n"
        "آزمون آشوب و تزریق خطا: خروجی پایهٔ f روی سطرهای X با "
        "خروجی زیر خطاهای تزریق‌شده در آزمون‌های بذردار سنجیده "
        "می‌شود ــ 'noise' نویز گاوسی با Sigma، 'dropout' صفرشدن "
        "مختصه‌ها با احتمال Prob، 'spike' ضرب مختصه‌ها در Factor، "
        "'nan' NaN شدن مختصه‌ها، 'bias' افزودن ثابت Bias، 'scale' "
        "ضرب کل ورودی در Factor، 'stuck' یخ‌زدن هر مختصه بر مقدار "
        "سطر نخست و 'delay' پس‌افتادن ورودی‌ها یک سطر. آزمون وقتی "
        "شکست می‌خورد که انحراف مقیاس‌شدهٔ خروجی سطری از Tol بگذرد "
        "یا f خطا دهد و ok آنگاه است که نرخ شکست هر خطا از "
        "MaxFailRate نگذرد. info نرخ شکست و انحراف میانگین و "
        "بیشینهٔ هر خطا را دارد.\n"
        "مثال: [ok, info] = chaostest(@(x) sum(x)/numel(x), "
        "[10 10 10; 20 20 20], 'Faults', {'noise'}, 'Sigma', "
        "0.01, 'Seed', 1, 'Tol', 0.1)")
    return {"chaostest": (chaostest, help_text, (-1, 2),
                          "آزمون و راستی‌آزمایی")}
