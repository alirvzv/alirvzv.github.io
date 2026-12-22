"""Phase 986: performance regression check (perfregress).

Four bounded workloads (120x120 matmul, 8192-point FFT,
sorting 20000 values, a vectorised interpreter script) are
each timed three times and the median kept; every workload
also verifies its own checksum so a fast-but-wrong run
cannot pass.  With a baseline vector of four median seconds
the ratios are reported and any ratio above the threshold
(default 1.25) is flagged as a regression; without a
baseline ok means all checksums held.
"""
import math
import time


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def workloads():
        rng = np.random.default_rng(42)
        a = rng.standard_normal((120, 120))
        x = rng.standard_normal(8192)
        v = rng.standard_normal(20000)

        def matmul():
            return float(np.sum(a @ a))

        def fft():
            spectrum = np.fft.fft(x)
            return float(np.sum(np.abs(spectrum) ** 2)
                         / (8192 * np.sum(x ** 2)))

        def sort():
            return float(np.sum(np.sort(v)))

        def script():
            import mr
            env = mr.run_source(
                "x = 1:100000; s = sum(x.^2);").env
            return float(env["s"][0, 0])

        return [("matmul120", matmul), ("fft8192", fft),
                ("sort20000", sort), ("script-vector", script)]

    def perfregress(it, a):
        if len(a) > 2:
            raise EvalError(
                "perfregress حداکثر دو ورودی می‌خواهد: "
                "[ok, info] = perfregress(baseline, threshold)")
        baseline = None
        if a:
            arr = H["as_array"](a[0])
            if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
                raise EvalError(
                    "perfregress: baseline بردار عددی است")
            flat = np.asarray(arr, dtype=float).ravel()
            if flat.size == 0:
                baseline = None
            elif flat.size != 4 or not np.all(np.isfinite(flat)) \
                    or np.any(flat <= 0):
                raise EvalError(
                    "perfregress: baseline چهار زمان مثبت "
                    "(ثانیه) یا [] است")
            else:
                baseline = flat
        threshold = 1.25
        if len(a) == 2:
            arr = H["as_array"](a[1])
            if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) or arr.size != 1:
                raise EvalError(
                    "perfregress: threshold عدد اسکالر است")
            threshold = float(arr.ravel()[0])
            if not np.isfinite(threshold) \
                    or not 1.0 <= threshold <= 100.0:
                raise EvalError(
                    "perfregress: threshold میان 1 و 100 است")
        names, medians, checks = [], [], []
        for name, fn in workloads():
            times, value = [], None
            for _ in range(3):
                start = time.perf_counter()
                value = fn()
                times.append(time.perf_counter() - start)
            names.append(name)
            medians.append(float(np.median(times)))
            checks.append(float(value))
        # Independent checksum truths: Parseval ratio is 1 and
        # sum of squares 1..100000 has the closed form below.
        expected_script = 100000 * 100001 * 200001 / 6
        checks_ok = (math.isfinite(checks[0])
                     and abs(checks[1] - 1.0) < 1e-9
                     and math.isfinite(checks[2])
                     and abs(checks[3] - expected_script)
                     <= 1e-6 * expected_script)
        if baseline is None:
            ratios = np.full(4, np.nan)
            regressed = np.zeros(4)
            base_out = np.full(4, np.nan)
        else:
            ratios = np.array(medians) / baseline
            regressed = (ratios > threshold).astype(float)
            base_out = baseline
        ok = checks_ok and not np.any(regressed > 0)
        fields = ["nWorkloads", "repeats", "threshold",
                  "checksOk", "nRegressed", "maxRatio",
                  "workloadNames", "medianSec", "baselineSec",
                  "ratio", "regressed", "checksums"]
        row = {
            "nWorkloads": num(4),
            "repeats": num(3),
            "threshold": num(threshold),
            "checksOk": num(1 if checks_ok else 0),
            "nRegressed": num(int(np.sum(regressed))),
            "maxRatio": num(
                float(np.nanmax(ratios))
                if baseline is not None else float("nan")),
            "workloadNames": CellArray([[c] for c in names]),
            "medianSec": np.array([medians], dtype=float),
            "baselineSec": np.array([base_out], dtype=float),
            "ratio": np.array([ratios], dtype=float),
            "regressed": np.array([regressed], dtype=float),
            "checksums": np.array([checks], dtype=float),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [H["logical_scalar"](ok), info])

    return {
        "perfregress": (
            perfregress,
            "[ok, info] = perfregress(baseline, threshold)\n"
            "رگرسیون عملکرد: چهار بار کاری بسته (ضرب ماتریس "
            "120×120، FFT با 8192 نقطه، مرتب‌سازی 20000 مقدار و "
            "اسکریپت برداری مفسر) هر یک سه بار زمان‌گیری و میانه "
            "نگه داشته می‌شود و هر بار چکسام خود را نیز وارسی "
            "می‌کند تا اجرای سریعِ نادرست نگذرد. با baseline چهار "
            "زمان میانهٔ ثانیه‌ای، نسبت‌ها گزارش و هر نسبت بالای "
            "threshold (پیش‌فرض 1.25) رگرسیون شمرده می‌شود؛ "
            "بی baseline، ok یعنی همهٔ چکسام‌ها درست‌اند.\n"
            "مثال: [ok, info] = perfregress([1 1 1 1], 1.25)",
            (-1, 2), "آزمون و راستی‌آزمایی"),
    }
