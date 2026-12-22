"""Phase 976: environment doctor (doctorcheck).

Diagnoses the runtime: Python >= 3.10, numpy and scipy present
with versions, a writable temp directory, and any extra modules
named by the caller.  A missing extra module is a failed check,
not an error -- that is the point of a doctor.  Score is
100 * passed / total.
"""
import importlib
import platform
import re
import sys
import tempfile

_MODULE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]

    def num(x):
        return np.array([[float(x)]])

    def texts(value):
        text = H["text_of"](value)
        if text is not None:
            return [text]
        if isinstance(value, CellArray):
            out = []
            for item in value.flat_column_major():
                t = H["text_of"](item)
                if t is None:
                    raise EvalError("doctorcheck: نام‌ها متنی‌اند")
                out.append(t)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError("doctorcheck: نام‌ها فهرست متنی‌اند")

    def module_check(name):
        try:
            mod = importlib.import_module(name)
        except Exception:
            return (name, 0, "not importable")
        version = str(getattr(mod, "__version__", "unknown"))
        return (name, 1, version)

    def doctorcheck(it, a):
        if len(a) > 1:
            raise EvalError(
                "doctorcheck حداکثر یک ورودی می‌خواهد: "
                "[score, info] = doctorcheck({'numpy'})")
        extra = []
        if a:
            extra = texts(a[0])
            if len(extra) > 50:
                raise EvalError(
                    "doctorcheck: حداکثر پنجاه ماژول اضافی")
            for name in extra:
                if not _MODULE.match(name.strip()):
                    raise EvalError(
                        f"doctorcheck: نام ماژول نامعتبر: {name}")
            extra = [n.strip() for n in extra]
        results = []
        py_ok = 1 if sys.version_info >= (3, 10) else 0
        results.append((
            "python", py_ok,
            ".".join(str(v) for v in sys.version_info[:3])))
        for name in ("numpy", "scipy"):
            results.append(module_check(name))
        try:
            with tempfile.NamedTemporaryFile(delete=True):
                pass
            results.append(("temp-writable", 1, tempfile.gettempdir()))
        except Exception:
            results.append(("temp-writable", 0, "not writable"))
        seen = {n for n, _, _ in results}
        for name in extra:
            if name not in seen:
                results.append(module_check(name))
                seen.add(name)
        n_ok = sum(ok for _, ok, _ in results)
        score = 100.0 * n_ok / len(results)
        fields = ["nChecks", "nOk", "nFail", "checks",
                  "python", "platform", "numpy", "scipy"]
        detail = {n: d for n, _, d in results}
        row = {
            "nChecks": num(len(results)),
            "nOk": num(n_ok),
            "nFail": num(len(results) - n_ok),
            "checks": CellArray(
                [[f"{n}:{'ok' if ok else 'FAIL'}:{d}"]
                 for n, ok, d in results]),
            "python": detail["python"],
            "platform": platform.system() or "unknown",
            "numpy": detail.get("numpy", ""),
            "scipy": detail.get("scipy", ""),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(score), info])

    return {
        "doctorcheck": (
            doctorcheck,
            "[score, info] = doctorcheck(modules)\n"
            "تشخیص‌گر محیط اجرا: پایتون ۳٫۱۰ به بالا، حضور numpy "
            "و scipy با نسخه‌شان، نوشتنی‌بودن پوشهٔ موقت و هر "
            "ماژول اضافی نام‌برده. ماژول گمشده خطا نیست، وارسی "
            "مردود است؛ کار doctor همین است. امتیاز صد برابر "
            "سهم وارسی‌های گذشته است و هر وارسی با جزئیاتش "
            "گزارش می‌شود.\n"
            "مثال: [score, info] = doctorcheck({'numpy', 'scipy'})",
            (-1, 2), "ابزار توسعه"),
    }
