"""Phase 985: MATLAB compatibility corpus (compatcorpus).

A corpus of fourteen small MATLAB-style snippets across five
categories (matrix, syntax, data, function, text), each run
through the real interpreter and compared with the value
MATLAB semantics dictate.  An optional category name runs
only that slice; ok when every selected snippet matches.
"""
import math
import time

_CASES = [
    ("matrix", "row-sums-end",
     "A = [1 2 3; 4 5 6]; s = sum(A, 2); e = A(end, end); "
     "v = [s; e];", "v", [6.0, 15.0, 6.0]),
    ("matrix", "transpose",
     "A = [1 2; 3 4]; B = A'; b = B(1, 2);", "b", [3.0]),
    ("matrix", "logical-index",
     "x = [1 5 3 8]; y = x(x > 3); s = sum(y);", "s", [13.0]),
    ("matrix", "magic",
     "A = magic(3); s = sum(A(:));", "s", [45.0]),
    ("syntax", "for-loop",
     "s = 0; for k = 1:10; s = s + k; end", "s", [55.0]),
    ("syntax", "while-loop",
     "s = 0; k = 1; while k <= 5; s = s + k; k = k + 1; end",
     "s", [15.0]),
    ("syntax", "if-else",
     "x = 7; if x > 5; y = 1; else; y = 0; end", "y", [1.0]),
    ("syntax", "switch",
     "x = 2; switch x; case 1; y = 10; case 2; y = 20; "
     "otherwise; y = 30; end", "y", [20.0]),
    ("syntax", "try-catch",
     "try; x = nosuchfn123(1); y = 0; catch; y = 1; end",
     "y", [1.0]),
    ("data", "cell-struct",
     "c = {'a', 42}; v = c{2}; st = struct('a', 3); "
     "w = st.a; z = [v w];", "z", [42.0, 3.0]),
    ("data", "sort-index",
     "A = [3 1 2]; [sv, idx] = sort(A); v = [sv idx];",
     "v", [1.0, 2.0, 3.0, 2.0, 3.0, 1.0]),
    ("function", "anonymous",
     "f = @(x) x.^2 + 1; y = f(3);", "y", [10.0]),
    ("function", "linspace-cumsum",
     "x = linspace(0, 1, 5); y = cumsum(x); v = [x(2) y(end)];",
     "v", [0.25, 2.5]),
    ("text", "sprintf-length",
     "t = sprintf('%d-%s', 42, 'ok'); n = length(t);",
     "n", [5.0]),
]
_CATEGORIES = ["matrix", "syntax", "data", "function", "text"]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def compatcorpus(it, a):
        if len(a) > 1:
            raise EvalError(
                "compatcorpus حداکثر یک ورودی می‌خواهد: "
                "[ok, info] = compatcorpus('matrix')")
        category = "all"
        if a:
            text = H["text_of"](a[0])
            if text is None or text.strip().lower() not in \
                    _CATEGORIES + ["all"]:
                raise EvalError(
                    "compatcorpus: رده یکی از 'all' و "
                    + " و ".join(f"'{c}'" for c in _CATEGORIES)
                    + " است")
            category = text.strip().lower()
        cases = [c for c in _CASES
                 if category == "all" or c[0] == category]
        import mr
        names, cats, oks, errs = [], [], [], []
        start = time.perf_counter()
        for cat, case_name, script, var, expected in cases:
            exp = np.array(expected, dtype=float).ravel()
            names.append(case_name)
            cats.append(cat)
            try:
                env = mr.run_source(script).env
                got = np.asarray(env[var], dtype=float).ravel()
                err = (float(np.max(np.abs(got - exp))
                             / (1.0 + np.max(np.abs(exp))))
                       if got.size == exp.size else math.inf)
            except Exception:
                err = math.inf
            errs.append(err)
            oks.append(1.0 if err <= 1e-9 else 0.0)
        elapsed = time.perf_counter() - start
        n = len(cases)
        n_pass = int(sum(oks))
        cat_names, cat_rate = [], []
        for cat in _CATEGORIES:
            idx = [i for i, c in enumerate(cats) if c == cat]
            if idx:
                cat_names.append(cat)
                cat_rate.append(
                    100.0 * sum(oks[i] for i in idx) / len(idx))
        finite = [e for e in errs if math.isfinite(e)]
        fields = ["nCases", "nPass", "nFail", "passRate",
                  "maxAbsErr", "elapsedSec", "category",
                  "caseNames", "caseCategories", "caseOk",
                  "caseErr", "categoryNames", "categoryPassRate"]
        row = {
            "nCases": num(n),
            "nPass": num(n_pass),
            "nFail": num(n - n_pass),
            "passRate": num(100.0 * n_pass / n),
            "maxAbsErr": num(max(finite) if finite else math.inf),
            "elapsedSec": num(elapsed),
            "category": CellArray([[category]]),
            "caseNames": CellArray([[c] for c in names]),
            "caseCategories": CellArray([[c] for c in cats]),
            "caseOk": np.array([oks], dtype=float),
            "caseErr": np.array([errs], dtype=float),
            "categoryNames": CellArray([[c] for c in cat_names]),
            "categoryPassRate": np.array([cat_rate], dtype=float),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [H["logical_scalar"](n_pass == n), info])

    return {
        "compatcorpus": (
            compatcorpus,
            "[ok, info] = compatcorpus(category)\n"
            "پیکرهٔ سازگاری متلب: چهارده قطعهٔ کوچک به سبک متلب در "
            "پنج ردهٔ matrix و syntax و data و function و text با "
            "مفسر واقعی اجرا و با مقداری که معنای متلب حکم می‌کند "
            "سنجیده می‌شود؛ ورودی اختیاری نام رده است و بی‌ورودی "
            "همهٔ پیکره اجرا می‌شود. ok یعنی همهٔ قطعه‌های برگزیده "
            "درست‌اند و info شمار و نرخ قبولی، نرخ هر رده و خطای "
            "هر مورد را دارد.\n"
            "مثال: [ok, info] = compatcorpus('matrix')",
            (-1, 2), "آزمون و راستی‌آزمایی"),
    }
