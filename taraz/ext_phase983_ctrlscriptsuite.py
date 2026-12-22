"""Phase 983: control-systems textbook script suite
(ctrlscriptsuite).

Runs nine self-contained control scripts through the
real interpreter (first-order step and impulse response,
steady state, DC gain, damping of 1/(s^2+s+1), poles of a
companion matrix, Bode magnitude/phase at w=1 and
controllability determinant) against analytic answers."""
import math
import time


_CASES = [('step-final', '[y, t, info] = step(tf(1, [1 1]), 0:0.1:5); v = y(end);', 'v', [0.9932620530009145]), ('step-steady', '[y, t, info] = step(tf(1, [1 1]), 0:0.1:5); v = info.SteadyState;', 'v', [1.0]), ('dc-gain', 'k = dcgain(tf(2, [1 3]));', 'k', [0.6666666666666666]), ('damping-wn', '[wn, z, p] = damp(tf(1, [1 1 1]));', 'wn', [1.0, 1.0]), ('damping-zeta', '[wn, z, p] = damp(tf(1, [1 1 1]));', 'z', [0.5, 0.5]), ('impulse-final', '[y, t] = impulse(tf(1, [1 1]), 0:0.5:2); v = y(end);', 'v', [0.1353352832366127]), ('poles', 'A = [0 1; -2 -3]; e = sort(eig(A));', 'e', [-2.0, -1.0]), ('bode-w1', '[mag, ph, w] = bode(tf(1, [1 1]), 1); v = [mag(1) ph(1)];', 'v', [0.7071067811865475, -45.0]), ('controllability', 'A = [0 1; -2 -3]; B = [0; 1]; C = ctrb(A, B); d = det(C);', 'd', [-1.0])]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def ctrlscriptsuite(it, a):
        if len(a) > 1:
            raise EvalError(
                "ctrlscriptsuite حداکثر یک ورودی می‌خواهد: "
                "[ok, info] = ctrlscriptsuite(tol)")
        tol = 1e-6
        if a:
            arr = H["as_array"](a[0])
            if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) or arr.size != 1:
                raise EvalError("ctrlscriptsuite: tol عدد اسکالر است")
            tol = float(arr.ravel()[0])
            if not np.isfinite(tol) or not 0 < tol <= 1:
                raise EvalError(
                    "ctrlscriptsuite: tol در بازهٔ (0, 1] است")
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
        "ctrlscriptsuite": (
            ctrlscriptsuite,
            "[ok, info] = ctrlscriptsuite(tol)\n"
            'مجموعهٔ اسکریپت درسی کنترل با پاسخ معلوم: نه اسکریپت خودبسنده '
            '(پاسخ پله و ضربهٔ مرتبهٔ یک و مقدار ماندگار، بهرهٔ DC، میرایی '
            '1/(s^2+s+1)، قطب\u200cهای ماتریس همراه، اندازه و فاز بود در w=1 و '
            'دترمینان کنترل\u200cپذیری) با مفسر واقعی اجرا و با پاسخ تحلیلی سنجیده '
            'می\u200cشود. ok یعنی همهٔ موارد درون tol نسبی\u200cاند (پیش\u200cفرض 1e-6) و '
            'info شمار و نرخ قبولی، بیشینهٔ خطا و جزئیات هر مورد را دارد.'
            "\n"
            "مثال: [ok, info] = ctrlscriptsuite()",
            (-1, 2), "آزمون و راستی‌آزمایی"),
    }
