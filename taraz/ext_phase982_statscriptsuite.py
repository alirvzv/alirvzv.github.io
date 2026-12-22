"""Phase 982: statistics textbook script suite
(statscriptsuite).

Runs ten self-contained statistics scripts through the
real interpreter (mean/variance/std, normal CDF and
quantile, binomial and Poisson CDF, correlation, sample
quantile/median, exact linear regression) against known
answers; ok when every case is within tol (default 1e-6)."""
import math
import time


_CASES = [('mean', 'x = [2 4 4 4 5 5 7 9]; m = mean(x);', 'm', [5.0]), ('variance', 'x = [2 4 4 4 5 5 7 9]; v = var(x);', 'v', [4.571428571428571]), ('std', 'x = [2 4 4 4 5 5 7 9]; s = std(x);', 's', [2.138089935299395]), ('normcdf', 'p = normcdf(1.96);', 'p', [0.9750021048517795]), ('norminv', 'q = norminv(0.975);', 'q', [1.959963984540054]), ('binocdf', 'p = binocdf(5, 10, 0.5);', 'p', [0.623046875]), ('poisscdf', 'p = poisscdf(2, 3);', 'p', [0.42319008112684353]), ('correlation', 'R = corrcoef([1 2; 2 4; 3 6; 4 8]); r = R(1, 2);', 'r', [1.0]), ('quantile-median', 'y = quantile([1 2 3 4], 0.75); md = median([3 1 4 1 5]); v = [y md];', 'v', [3.25, 3.0]), ('regression', '[b, bint, r, rint, stats] = regress([3; 5; 7; 9], [ones(4, 1) [1; 2; 3; 4]]);', 'b', [1.0, 2.0])]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def statscriptsuite(it, a):
        if len(a) > 1:
            raise EvalError(
                "statscriptsuite حداکثر یک ورودی می‌خواهد: "
                "[ok, info] = statscriptsuite(tol)")
        tol = 1e-6
        if a:
            arr = H["as_array"](a[0])
            if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) or arr.size != 1:
                raise EvalError("statscriptsuite: tol عدد اسکالر است")
            tol = float(arr.ravel()[0])
            if not np.isfinite(tol) or not 0 < tol <= 1:
                raise EvalError(
                    "statscriptsuite: tol در بازهٔ (0, 1] است")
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
        "statscriptsuite": (
            statscriptsuite,
            "[ok, info] = statscriptsuite(tol)\n"
            'مجموعهٔ اسکریپت درسی آمار با پاسخ معلوم: ده اسکریپت خودبسنده '
            '(میانگین و واریانس و انحراف معیار، تابع توزیع و چندک نرمال، توزیع '
            'دوجمله\u200cای و پواسون، همبستگی، چندک و میانه و رگرسیون خطی دقیق) با '
            'مفسر واقعی اجرا و با پاسخ معلوم سنجیده می\u200cشود. ok یعنی همهٔ موارد '
            'درون tol نسبی\u200cاند (پیش\u200cفرض 1e-6) و info شمار و نرخ قبولی، بیشینهٔ '
            'خطا، نام و خطای هر مورد و مقدار موردانتظار و واقعی را دارد.'
            "\n"
            "مثال: [ok, info] = statscriptsuite()",
            (-1, 2), "آزمون و راستی‌آزمایی"),
    }
