"""Phase 944: boundary test-data generation (boundarygen).

boundarygen(lo, hi, ...) generates test inputs for variables
bounded by [lo, hi] by the classic methods: 'bva' boundary
value analysis (nominal centre plus each variable at min,
min+eps, max-eps, max: 4d+1 cases), 'robust' (also just
outside the bounds: 6d+1), 'worst' (full cartesian product of
the five boundary values), 'pairwise' (a covering array over
'Levels' values per variable, greedily built and verified to
cover every pair of values) and 'lhs' (Latin hypercube sample
of 'N' points, stratified in every dimension).  Integer
variables ('Integer' mask) get eps 1 and rounded values.
"""
import itertools


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def bounds(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(
                f"boundarygen: {name} بردار عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(
                    f"boundarygen: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(
                f"boundarygen: {name} بردار ناتهی است")
        arr = arr.ravel()
        if not np.all(np.isfinite(arr)):
            raise EvalError(
                f"boundarygen: {name} متناهی است")
        return arr

    def opt_int(opts, key, default, lo, hi):
        if key not in opts:
            return default
        arr = H["as_array"](opts[key])
        if np.iscomplexobj(arr) or arr.size != 1:
            raise EvalError(
                f"boundarygen: {key} عدد صحیح است")
        v = float(arr.ravel()[0])
        if v != int(v) or not lo <= v <= hi:
            raise EvalError(
                f"boundarygen: {key} عدد صحیح میان {lo} و "
                f"{hi} است")
        return int(v)

    def boundarygen(it, a):
        if len(a) < 2:
            raise EvalError(
                "boundarygen دو ورودی می‌خواهد: [X, info] = "
                "boundarygen(lo, hi, 'Method', m, 'Seed', s)")
        lo = bounds(a[0], "lo")
        hi = bounds(a[1], "hi")
        if lo.size == 1 and hi.size > 1:
            lo = np.full(hi.size, lo[0])
        if hi.size == 1 and lo.size > 1:
            hi = np.full(lo.size, hi[0])
        if lo.size != hi.size:
            raise EvalError(
                "boundarygen: lo و hi هم‌بُعدند (اسکالر پخش "
                "می‌شود)")
        if np.any(lo > hi):
            raise EvalError(
                "boundarygen: هر lo از hi خودش بزرگ‌تر نیست")
        dim = lo.size
        if dim > 100:
            raise EvalError(
                "boundarygen: بُعد بیش از اندازه است")
        opts = H["name_value"](
            "boundarygen", list(a[2:]),
            ["Method", "Seed", "N", "Levels", "Eps",
             "Integer"]) if len(a) > 2 else {}
        method = "bva"
        if "Method" in opts:
            method = H["text_of"](opts["Method"])
            if method is None or method.strip().lower() not in (
                    "bva", "robust", "worst", "pairwise", "lhs"):
                raise EvalError(
                    "boundarygen: Method یکی از 'bva' و "
                    "'robust' و 'worst' و 'pairwise' و 'lhs' است")
            method = method.strip().lower()
        seed = opt_int(opts, "Seed", 1, 0, 2 ** 31 - 1)
        n = opt_int(opts, "N", 20, 1, 1000000)
        levels_k = opt_int(opts, "Levels", 3, 2, 10)
        integer = np.zeros(dim, dtype=bool)
        if "Integer" in opts:
            arr = H["as_array"](opts["Integer"])
            if np.iscomplexobj(arr):
                raise EvalError(
                    "boundarygen: Integer ماسک منطقی است")
            arr = np.asarray(arr, dtype=float).ravel()
            if arr.size == 1:
                integer[:] = arr[0] != 0
            elif arr.size == dim:
                integer = arr != 0
            else:
                raise EvalError(
                    "boundarygen: Integer اسکالر یا هم‌بُعد lo "
                    "است")
        eps = (hi - lo) * 1e-6
        eps = np.where(integer, 1.0, eps)
        if "Eps" in opts:
            given = bounds(opts["Eps"], "Eps")
            if given.size == 1:
                eps = np.full(dim, given[0])
            elif given.size == dim:
                eps = given
            else:
                raise EvalError(
                    "boundarygen: Eps اسکالر یا هم‌بُعد lo است")
            if np.any(eps < 0):
                raise EvalError(
                    "boundarygen: Eps نامنفی است")
        nominal = (lo + hi) / 2
        nominal = np.where(integer, np.round(nominal), nominal)

        def finish(rows, labels, pair_coverage=float("nan"),
                   levels=None):
            X = np.array(rows, dtype=float).reshape(-1, dim)
            if np.any(integer):
                X[:, integer] = np.round(X[:, integer])
            fields = ["method", "nCases", "dim", "nominal",
                      "eps", "labels", "pairCoverage", "levels"]
            row = {
                "method": method,
                "nCases": num(X.shape[0]),
                "dim": num(dim),
                "nominal": nominal.reshape(1, -1),
                "eps": eps.reshape(1, -1),
                "labels": CellArray([labels]),
                "pairCoverage": num(pair_coverage),
                "levels": levels if levels is not None
                else np.zeros((1, 0)),
            }
            return multi_out(
                it, [X, StructArray(fields, [[row]])])

        if method in ("bva", "robust"):
            rows = [nominal.copy()]
            labels = ["nominal"]
            for j in range(dim):
                values = [lo[j], lo[j] + eps[j],
                          hi[j] - eps[j], hi[j]]
                names = ["min", "min+eps", "max-eps", "max"]
                if method == "robust":
                    values = [lo[j] - eps[j]] + values \
                        + [hi[j] + eps[j]]
                    names = ["min-eps"] + names + ["max+eps"]
                for value, tag in zip(values, names):
                    row = nominal.copy()
                    row[j] = value
                    rows.append(row)
                    labels.append(f"x{j + 1}={tag}")
            return finish(rows, labels)

        if method == "worst":
            if 5 ** dim > 100000:
                raise EvalError(
                    "boundarygen: بدترین‌حالت 5^dim مورد است و "
                    "از سقف گذشت؛ dim را کم کن یا 'pairwise' "
                    "بگیر")
            per_var = [[lo[j], lo[j] + eps[j], nominal[j],
                        hi[j] - eps[j], hi[j]]
                       for j in range(dim)]
            rows = [np.array(combo)
                    for combo in itertools.product(*per_var)]
            labels = [f"worst-{i + 1}"
                      for i in range(len(rows))]
            return finish(rows, labels)

        if method == "lhs":
            rng = np.random.default_rng(seed)
            unit = np.zeros((n, dim))
            for j in range(dim):
                strata = rng.permutation(n)
                unit[:, j] = (strata + rng.random(n)) / n
            rows = lo + unit * (hi - lo)
            labels = [f"lhs-{i + 1}" for i in range(n)]
            return finish(list(rows), labels)

        # Pairwise covering array over Levels values per variable.
        if dim > 20:
            raise EvalError(
                "boundarygen: pairwise تا 20 متغیر است")
        levels = np.array([
            np.linspace(lo[j], hi[j], levels_k)
            for j in range(dim)])
        if np.any(integer):
            levels[integer] = np.round(levels[integer])
        if dim == 1:
            rows = [[levels[0, k]] for k in range(levels_k)]
            return finish(rows,
                          [f"pairwise-{i + 1}"
                           for i in range(levels_k)],
                          pair_coverage=1.0, levels=levels)
        uncovered = set()
        for i in range(dim):
            for j in range(i + 1, dim):
                for u in range(levels_k):
                    for v in range(levels_k):
                        uncovered.add((i, j, u, v))
        total_pairs = len(uncovered)
        rng = np.random.default_rng(seed)
        pairs_per_row = dim * (dim - 1) // 2
        n_candidates = max(200, min(
            2000, 200000 // max(1, pairs_per_row)))
        chosen = []
        while uncovered and len(chosen) < 10000:
            candidates = rng.integers(
                0, levels_k, size=(n_candidates, dim))
            best, best_gain = None, -1
            for cand in candidates:
                gain = 0
                for i in range(dim):
                    ci = int(cand[i])
                    for j in range(i + 1, dim):
                        if (i, j, ci, int(cand[j])) in uncovered:
                            gain += 1
                if gain > best_gain:
                    best, best_gain = cand.copy(), gain
                    if gain == pairs_per_row:
                        break
            if best_gain <= 0:
                break
            chosen.append(best)
            for i in range(dim):
                for j in range(i + 1, dim):
                    uncovered.discard(
                        (i, j, int(best[i]), int(best[j])))
        coverage = 1 - len(uncovered) / total_pairs
        rows = [[levels[j, int(idx[j])] for j in range(dim)]
                for idx in chosen]
        labels = [f"pairwise-{i + 1}"
                  for i in range(len(rows))]
        return finish(rows, labels, pair_coverage=coverage,
                      levels=levels)

    help_text = (
        "[X, info] = boundarygen(lo, hi, 'Method', m, 'Seed', s, "
        "'N', n, 'Levels', k, 'Eps', e, 'Integer', mask)\n"
        "تولید دادهٔ آزمون مرزی برای متغیرهای کران‌دار [lo, hi] با "
        "روش‌های کلاسیک: 'bva' تحلیل مقدار مرزی (مرکز اسمی و هر "
        "متغیر در min و min+eps و max-eps و max، یعنی 4d+1 مورد)، "
        "'robust' با دو نقطهٔ درست بیرون کران‌ها (6d+1 مورد)، "
        "'worst' ضرب دکارتی کامل پنج مقدار مرزی، 'pairwise' آرایهٔ "
        "پوششی روی Levels مقدار هر متغیر که حریصانه ساخته و پوشش "
        "هر جفت مقدارش وارسی می‌شود و 'lhs' نمونهٔ ابرمکعب لاتین "
        "N نقطه‌ای لایه‌بندی‌شده در هر بُعد. متغیر صحیح با ماسک "
        "Integer اپسیلون یک و مقدارهای گرد دارد. info روش، شمار "
        "موردها، نقطهٔ اسمی، اپسیلون‌ها، برچسب هر مورد و پوشش "
        "جفتی را دارد.\n"
        "مثال: [X, info] = boundarygen([0 0], [10 20], "
        "'Method', 'robust')")
    return {"boundarygen": (boundarygen, help_text, (-1, 2),
                            "آزمون و راستی‌آزمایی")}
