"""Phase 981: operations-research textbook script suite
(orscriptsuite).

Runs eight self-contained OR scripts through the real
interpreter (LP, knapsack, shortest path, max flow, MST,
assignment, M/M/1 queue) and compares each result with its
known textbook answer; ok when every case is within tol
(relative, default 1e-6)."""
import math
import time


_CASES = [('lp-objective', '[x, f] = linprog([-3; -5], [1 0; 0 2; 3 2], [4; 12; 18]);', 'f', [-36.0]), ('lp-vertex', '[x, f] = linprog([-3; -5], [1 0; 0 2; 3 2], [4; 12; 18]);', 'x', [2.0, 6.0]), ('knapsack', '[best, items, w] = knap01([2 3 4 5], [3 4 5 6], 5);', 'best', [7.0]), ('shortest-path', '[d, p] = shortestpath([0 1 inf 4; inf 0 2 inf; inf inf 0 1; inf inf inf 0], 1, 4); v = d(end);', 'v', [4.0]), ('max-flow', '[fl, F] = maxflow2([0 3 2 0; 0 0 1 2; 0 0 0 3; 0 0 0 0], 1, 4);', 'fl', [5.0]), ('mst', '[T, tot] = mstkruskal([0 4 2 inf; 4 0 1 5; 2 1 0 8; inf 5 8 0]);', 'tot', [8.0]), ('assignment', '[pairs, tot] = hungarian2([9 2 7; 6 4 3; 5 8 1]);', 'tot', [9.0]), ('mm1-queue', 'r = mm1(8, 10);', 'r', [0.8, 4.0, 3.2, 0.5, 0.4])]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def orscriptsuite(it, a):
        if len(a) > 1:
            raise EvalError(
                "orscriptsuite حداکثر یک ورودی می‌خواهد: "
                "[ok, info] = orscriptsuite(tol)")
        tol = 1e-6
        if a:
            arr = H["as_array"](a[0])
            if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) or arr.size != 1:
                raise EvalError("orscriptsuite: tol عدد اسکالر است")
            tol = float(arr.ravel()[0])
            if not np.isfinite(tol) or not 0 < tol <= 1:
                raise EvalError(
                    "orscriptsuite: tol در بازهٔ (0, 1] است")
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
        "orscriptsuite": (
            orscriptsuite,
            "[ok, info] = orscriptsuite(tol)\n"
            'مجموعهٔ اسکریپت درسی تحقیق در عملیات با پاسخ معلوم: هشت اسکریپت '
            'خودبسنده (برنامه\u200cریزی خطی و رأس بهینه، کوله\u200cپشتی، کوتاه\u200cترین مسیر، '
            'بیشینهٔ جریان، درخت پوشای کمینه، تخصیص و صف M/M/1) با مفسر واقعی '
            'اجرا و با پاسخ کتابی سنجیده می\u200cشود. ok یعنی همهٔ موارد درون tol '
            'نسبی\u200cاند (پیش\u200cفرض 1e-6) و info شمار قبولی، نرخ قبولی، بیشینهٔ خطا، '
            'نام و خطای هر مورد و مقدار موردانتظار و واقعی را دارد.'
            "\n"
            "مثال: [ok, info] = orscriptsuite()",
            (-1, 2), "آزمون و راستی‌آزمایی"),
    }
