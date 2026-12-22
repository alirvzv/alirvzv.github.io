"""Phase 871: precise adaptive benchmarking (benchPrecise).

benchmark/timeit fix the repeat count in advance.  benchPrecise
calibrates an inner loop so every sample spans at least ~1 ms
(timer resolution stops dominating), then keeps sampling until the
95% confidence interval of the median is relatively narrow
(TargetRelErr) or MaxRepeats is reached, and reports whether it
converged.  The median CI uses the normal approximation
1.96 * 1.2533 * sigma / sqrt(n).
"""
import math
import statistics
import time


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def bench_precise(it, a):
        if not a or type(a[0]).__name__ != "FunctionHandle":
            raise EvalError(
                "benchPrecise دستگیرهٔ بی‌ورودی می‌خواهد: "
                "[t, info] = benchPrecise(@() f())")
        opts = H["name_value"](
            "benchPrecise", list(a[1:]),
            ["TargetRelErr", "MaxRepeats", "MinRepeats", "Warmup"]) \
            if len(a) > 1 else {}
        target = float(H["scalar"](opts["TargetRelErr"])) \
            if "TargetRelErr" in opts else 0.05
        max_repeats = int(H["scalar"](opts["MaxRepeats"])) \
            if "MaxRepeats" in opts else 200
        min_repeats = int(H["scalar"](opts["MinRepeats"])) \
            if "MinRepeats" in opts else 10
        warmup = int(H["scalar"](opts["Warmup"])) \
            if "Warmup" in opts else 3
        if not 0 < target < 1:
            raise EvalError(
                "benchPrecise: TargetRelErr میان 0 و 1 است")
        if not 2 <= min_repeats <= max_repeats <= 10000:
            raise EvalError(
                "benchPrecise: 2 <= MinRepeats <= MaxRepeats "
                "<= 10000 است")
        if not 0 <= warmup <= 1000:
            raise EvalError("benchPrecise: Warmup میان 0 و 1000 است")
        handle = a[0]
        # Calibrate the inner loop: grow until one sample spans
        # at least 1 ms, so timer granularity is negligible.
        inner = 1
        while True:
            start = time.perf_counter()
            for _ in range(inner):
                it.call_handle(handle, [], 0)
            elapsed = time.perf_counter() - start
            if elapsed >= 0.001 or inner >= 100000:
                break
            inner *= 10
        for _ in range(warmup):
            for _ in range(inner):
                it.call_handle(handle, [], 0)
        times = []
        converged = False
        median = mean = std = rel_err = 0.0
        while len(times) < max_repeats:
            start = time.perf_counter()
            for _ in range(inner):
                it.call_handle(handle, [], 0)
            times.append((time.perf_counter() - start) / inner)
            if len(times) >= min_repeats:
                median = statistics.median(times)
                std = statistics.pstdev(times)
                if median > 0:
                    rel_err = (1.96 * 1.2533 * std
                               / math.sqrt(len(times)) / median)
                    if rel_err <= target:
                        converged = True
                        break
        median = statistics.median(times)
        mean = statistics.fmean(times)
        std = statistics.pstdev(times) if len(times) > 1 else 0.0
        half = 1.96 * 1.2533 * std / math.sqrt(len(times))
        rel_err = half / median if median > 0 else math.inf
        fields = ["median", "mean", "std", "ciLow", "ciHigh",
                  "relErr", "repeats", "inner", "warmup",
                  "converged", "targetRelErr", "minTime",
                  "maxTime", "totalTime", "times"]
        row = {
            "median": num(median),
            "mean": num(mean),
            "std": num(std),
            "ciLow": num(max(median - half, 0.0)),
            "ciHigh": num(median + half),
            "relErr": num(rel_err),
            "repeats": num(len(times)),
            "inner": num(inner),
            "warmup": num(warmup),
            "converged": num(1 if converged else 0),
            "targetRelErr": num(target),
            "minTime": num(min(times)),
            "maxTime": num(max(times)),
            "totalTime": num(sum(times) * inner),
            "times": np.array([times], dtype=float),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(median), info])

    return {
        "benchPrecise": (
            bench_precise,
            "[t, info] = benchPrecise(@() f() [, 'TargetRelErr', r, "
            "'MaxRepeats', m, 'MinRepeats', n, 'Warmup', w])\n"
            "محک‌گیری دقیق و تطبیقی: نخست حلقهٔ درونی چنان تنظیم "
            "می‌شود که هر نمونه دست‌کم حدود ۱ میلی‌ثانیه بپاید تا "
            "دقت تایمر چیره نشود، سپس نمونه‌گیری تا باریک‌شدن بازهٔ "
            "اطمینان ۹۵٪ میانه به خطای نسبی TargetRelErr (پیش‌فرض "
            "۰٫۰۵) ادامه می‌یابد و سقف آن MaxRepeats است. info "
            "میانه و میانگین و انحراف معیار و ciLow و ciHigh و "
            "relErr و repeats و inner و converged را دارد؛ t همان "
            "میانه به ثانیه است.\n"
            "مثال: [t, info] = benchPrecise(@() sum(1:100), "
            "'MaxRepeats', 30)",
            (-1, 2), "سرعت و پروفایل"),
    }
