"""Phase 975: built-in self-test command (selftestcmd).

Runs deterministic numeric checks against hand-computed answers
(linear solve, FFT round trip, eigenvalues, sort, matrix
product, registry presence) and reports per-check residuals.
'quick' runs the first three, 'full' all six.  passed is 1
only when every residual is below 1e-9.
"""
import sys


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def checks():
        out = []
        # [2 1; 1 3] x = [5; 10]  ->  x = [1; 3] by hand.
        x = np.linalg.solve(np.array([[2.0, 1.0], [1.0, 3.0]]),
                            np.array([5.0, 10.0]))
        out.append(("linsolve",
                    float(np.max(np.abs(x - [1.0, 3.0])))))
        sig = np.array([1.0, 2.0, 3.0, 4.0])
        back = np.fft.ifft(np.fft.fft(sig)).real
        out.append(("fft-roundtrip",
                    float(np.max(np.abs(back - sig)))))
        vals = np.sort(np.linalg.eigvalsh(
            np.diag([3.0, 1.0, 2.0])).real)
        out.append(("eig-diag",
                    float(np.max(np.abs(vals - [1.0, 2.0, 3.0])))))
        out.append(("sort", float(np.max(np.abs(
            np.sort([5.0, 1.0, 4.0, 1.0]) - [1.0, 1.0, 4.0, 5.0])))))
        prod = np.array([[1.0, 2.0], [3.0, 4.0]]) @ \
            np.array([[5.0, 6.0], [7.0, 8.0]])
        out.append(("matmul", float(np.max(np.abs(
            prod - [[19.0, 22.0], [43.0, 50.0]])))))
        import mr
        present = all(n in mr.BUILTINS
                      for n in ("zeros", "ones", "eye"))
        out.append(("registry", 0.0 if present else 1.0))
        return out

    def selftestcmd(it, a):
        if len(a) > 1:
            raise EvalError(
                "selftestcmd حداکثر یک ورودی می‌خواهد: "
                "[passed, info] = selftestcmd('full')")
        level = "full"
        if a:
            level = H["text_of"](a[0])
            if level is None or level.strip().lower() not in (
                    "quick", "full"):
                raise EvalError(
                    "selftestcmd: سطح quick یا full است")
            level = level.strip().lower()
        results = checks()
        if level == "quick":
            results = results[:3]
        residuals = [r for _, r in results]
        passed = 1 if all(r < 1e-9 for r in residuals) else 0
        fields = ["level", "nChecks", "nPassed", "checks",
                  "residuals", "maxResidual", "version",
                  "python"]
        row = {
            "level": level,
            "nChecks": num(len(results)),
            "nPassed": num(sum(1 for r in residuals if r < 1e-9)),
            "checks": CellArray([[n] for n, _ in results]),
            "residuals": np.array([residuals], dtype=float),
            "maxResidual": num(max(residuals)),
            "version": str(H.get("version", "")),
            "python": ".".join(
                str(v) for v in sys.version_info[:3]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(passed), info])

    return {
        "selftestcmd": (
            selftestcmd,
            "[passed, info] = selftestcmd(level)\n"
            "فرمان خودآزمایی درون‌ساخته: وارسی‌های عددی قطعی را "
            "بر پاسخ‌های دست‌حساب می‌سنجد؛ حل دستگاه خطی، رفت‌و"
            "برگشت FFT، مقادیر ویژه، مرتب‌سازی، ضرب ماتریسی و "
            "حضور توابع پایه در ثبت. سطح quick سه وارسی نخست و "
            "full هر شش را می‌راند و passed تنها وقتی یک است که "
            "همهٔ مانده‌ها زیر 1e-9 باشند. ماندهٔ هر وارسی جدا "
            "گزارش می‌شود.\n"
            "مثال: [passed, info] = selftestcmd('quick')",
            (-1, 2), "ابزار توسعه"),
    }
