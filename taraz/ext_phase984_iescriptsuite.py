"""Phase 984: industrial-engineering textbook script suite
(iescriptsuite).

Runs eight self-contained IE scripts through the real
interpreter (EOQ, EPQ, reorder point with safety stock,
OEE, takt time, break-even, newsvendor critical fractile
and Little's law) against known textbook answers."""
import math
import time


_CASES = [('eoq', 'Q = eoq(10000, 50, 2);', 'Q', [707.1067811865476]), ('epq', '[Q, Imax, TC] = epq(10000, 50, 2, 100, 40);', 'Q', [912.8709291752768]), ('reorder-point', '[r, ss] = rop(20, 5, 4, 1.65);', 'r', [114.75804865149861]), ('oee', '[o, info] = oee(480, 60, 0.5, 760, 722, 1440);', 'o', [0.7520833333333332]), ('takt', 't = takt(450, 90);', 't', [5.0]), ('break-even', '[u, info] = breakeven(10000, 50, 30);', 'u', [500.0]), ('newsvendor', '[Q, cf] = newsvendor(100, 20, 9, 1); v = [Q cf];', 'v', [125.63103131089201, 0.9]), ('little-law', 'lam = 8; W = 0.5; L = lam * W;', 'L', [4.0])]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def iescriptsuite(it, a):
        if len(a) > 1:
            raise EvalError(
                "iescriptsuite حداکثر یک ورودی می‌خواهد: "
                "[ok, info] = iescriptsuite(tol)")
        tol = 1e-6
        if a:
            arr = H["as_array"](a[0])
            if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) or arr.size != 1:
                raise EvalError("iescriptsuite: tol عدد اسکالر است")
            tol = float(arr.ravel()[0])
            if not np.isfinite(tol) or not 0 < tol <= 1:
                raise EvalError(
                    "iescriptsuite: tol در بازهٔ (0, 1] است")
        import mr
        names, oks, errs, expecteds, actuals = [], [], [], [], []
        start = time.perf_counter()
        for case_name, script, var, expected in _CASES:
            exp = np.array(expected, dtype=float).ravel()
            names.append(case_name)
            expecteds.append(np.array([exp], dtype=float))
            try:
                env = mr.run_source(script).env
                got = np.asarray(env[var], dtype=float).ravel()
                if got.size != exp.size:
                    err = math.inf
                    actuals.append(np.array([got], dtype=float))
                else:
                    err = float(np.max(np.abs(got - exp))
                                / (1.0 + np.max(np.abs(exp))))
                    actuals.append(np.array([got], dtype=float))
            except Exception:
                err = math.inf
                actuals.append(np.zeros((1, 0)))
            errs.append(err)
            oks.append(1.0 if err <= tol else 0.0)
        elapsed = time.perf_counter() - start
        n = len(_CASES)
        n_pass = int(sum(oks))
        finite = [e for e in errs if math.isfinite(e)]
        fields = ["nCases", "nPass", "nFail", "passRate",
                  "maxAbsErr", "tol", "elapsedSec", "caseNames",
                  "caseOk", "caseErr", "caseExpected",
                  "caseActual"]
        row = {
            "nCases": num(n),
            "nPass": num(n_pass),
            "nFail": num(n - n_pass),
            "passRate": num(100.0 * n_pass / n),
            "maxAbsErr": num(max(finite) if finite else math.inf),
            "tol": num(tol),
            "elapsedSec": num(elapsed),
            "caseNames": CellArray([[c] for c in names]),
            "caseOk": np.array([oks], dtype=float),
            "caseErr": np.array([errs], dtype=float),
            "caseExpected": CellArray([[e] for e in expecteds]),
            "caseActual": CellArray([[e] for e in actuals]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [H["logical_scalar"](n_pass == n), info])

    return {
        "iescriptsuite": (
            iescriptsuite,
            "[ok, info] = iescriptsuite(tol)\n"
            'مجموعهٔ اسکریپت درسی مهندسی صنایع با پاسخ معلوم: هشت اسکریپت '
            'خودبسنده (EOQ و EPQ، نقطهٔ سفارش با ذخیرهٔ اطمینان، OEE، زمان '
            'تاکت، نقطهٔ سربه\u200cسر، روزنامه\u200cفروش و قانون لیتل) با مفسر واقعی '
            'اجرا و با پاسخ کتابی سنجیده می\u200cشود. ok یعنی همهٔ موارد درون tol '
            'نسبی\u200cاند (پیش\u200cفرض 1e-6) و info شمار و نرخ قبولی، بیشینهٔ خطا، '
            'نام و خطای هر مورد و مقدار موردانتظار و واقعی را دارد.'
            "\n"
            "مثال: [ok, info] = iescriptsuite()",
            (-1, 2), "آزمون و راستی‌آزمایی"),
    }
