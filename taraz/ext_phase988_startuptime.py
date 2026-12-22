"""Phase 988: startup time measurement (startuptime).

Cold startup is measured honestly: a fresh interpreter
subprocess imports the whole taraz module (extensions
included) and prints its version, repeated 1..5 times with
a hard timeout each.  Beside it, the in-process cost of
running a trivial script five times is reported.  ok means
the median cold start is within budgetSec (default 10).
"""
import os
import subprocess
import sys
import time


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def scalar_arg(value, name, lo, hi, integer=False):
        arr = H["as_array"](value)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) or arr.size != 1:
            raise EvalError(f"startuptime: {name} عدد اسکالر است")
        v = float(arr.ravel()[0])
        if integer and v != int(v):
            raise EvalError(
                f"startuptime: {name} عدد صحیح است")
        if not np.isfinite(v) or not lo <= v <= hi:
            raise EvalError(
                f"startuptime: {name} میان {lo} و {hi} است")
        return int(v) if integer else v

    def startuptime(it, a):
        if len(a) > 2:
            raise EvalError(
                "startuptime حداکثر دو ورودی می‌خواهد: "
                "[ok, info] = startuptime(repeats, budgetSec)")
        repeats = 3
        budget = 10.0
        if len(a) >= 1:
            repeats = scalar_arg(a[0], "repeats", 1, 5,
                                 integer=True)
        if len(a) == 2:
            budget = scalar_arg(a[1], "budgetSec", 0.001, 3600)
        import mr
        here = os.path.dirname(os.path.abspath(mr.__file__))
        times = []
        version = ""
        for _ in range(repeats):
            start = time.perf_counter()
            try:
                proc = subprocess.run(
                    [sys.executable, "-c",
                     "import mr; print(mr.VERSION)"],
                    cwd=here, capture_output=True, text=True,
                    timeout=120)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise EvalError(
                    "startuptime: زیرفرایند آغازبه‌کار "
                    f"ناموفق بود: {exc}")
            times.append(time.perf_counter() - start)
            if proc.returncode != 0:
                raise EvalError(
                    "startuptime: واردکردن mr در زیرفرایند "
                    "خطا داد: " + proc.stderr.strip()[-200:])
            version = proc.stdout.strip()
        script_times = []
        for _ in range(5):
            start = time.perf_counter()
            env = mr.run_source("x = 1 + 1;").env
            script_times.append(time.perf_counter() - start)
        if float(env["x"][0, 0]) != 2.0:
            raise EvalError(
                "startuptime: اسکریپت بدیهی پاسخ نادرست داد")
        median = float(np.median(times))
        ok = median <= budget
        fields = ["nRepeats", "budgetSec", "medianSec",
                  "minSec", "maxSec", "meanSec", "timesSec",
                  "scriptMedianSec", "version"]
        row = {
            "nRepeats": num(repeats),
            "budgetSec": num(budget),
            "medianSec": num(median),
            "minSec": num(min(times)),
            "maxSec": num(max(times)),
            "meanSec": num(float(np.mean(times))),
            "timesSec": np.array([times], dtype=float),
            "scriptMedianSec": num(
                float(np.median(script_times))),
            "version": CellArray([[version]]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [H["logical_scalar"](ok), info])

    return {
        "startuptime": (
            startuptime,
            "[ok, info] = startuptime(repeats, budgetSec)\n"
            "زمان آغازبه‌کار سرد راستین سنجیده می‌شود: زیرفرایند "
            "تازهٔ مفسر، کل ماژول تراز را با افزونه‌هایش وارد "
            "می‌کند و نسخه را چاپ می‌کند؛ repeats بار (1 تا 5، "
            "پیش‌فرض 3) با سقف زمانی سخت هر بار. کنارش هزینهٔ "
            "درون‌فرایندی اجرای اسکریپت بدیهی (میانهٔ پنج بار) "
            "گزارش می‌شود. ok یعنی میانهٔ آغاز سرد درون budgetSec "
            "(پیش‌فرض 10 ثانیه) است.\n"
            "مثال: [ok, info] = startuptime(1, 10)",
            (-1, 2), "آزمون و راستی‌آزمایی"),
    }
