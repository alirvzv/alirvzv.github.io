"""Phase 538: full AHP hierarchy synthesis (ahp2).

ahp2(criteria, alternatives) synthesizes global alternative scores
from the criteria pairwise matrix and one alternative pairwise
matrix per criterion (cell array or 3-D array, page per criterion).
ahp2(A) alone returns A's weights with the most inconsistent
judgment identified.  Weights are the principal eigenvector; the
geometric-mean weights are reported alongside.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    # Saaty random index for n = 1..15.
    RI = [0, 0, 0.58, 0.90, 1.12, 1.24, 1.32, 1.41, 1.45, 1.49,
          1.51, 1.48, 1.56, 1.57, 1.59]

    def pairwise(v, name):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError(f"ahp2: {name} باید ماتریس عددی حقیقی باشد")
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1] \
                or arr.shape[0] == 0:
            raise EvalError(f"ahp2: {name} ماتریس مربعی ناتهی مقایسهٔ "
                            "زوجی است")
        if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
            raise EvalError(f"ahp2: درایه‌های {name} مثبت و متناهی‌اند")
        if np.max(np.abs(np.diag(arr) - 1)) > 1e-9:
            raise EvalError(f"ahp2: قطر {name} باید 1 باشد")
        if np.max(np.abs(arr * arr.T - 1)) > 1e-6:
            raise EvalError(f"ahp2: {name} وارون‌پذیر است: "
                            "A(i,j) = 1/A(j,i)")
        return arr

    def weights_of(A):
        vals, vecs = np.linalg.eig(A)
        idx = int(np.argmax(vals.real))
        lam = float(vals[idx].real)
        w = np.abs(vecs[:, idx].real)
        w = w / np.sum(w)
        n = A.shape[0]
        ci = (lam - n) / (n - 1) if n > 1 else 0.0
        ri = RI[n - 1] if n <= len(RI) else 1.59
        cr = ci / ri if ri > 0 else 0.0
        geo = np.exp(np.mean(np.log(A), axis=1))
        geo = geo / np.sum(geo)
        return w, lam, ci, cr, geo

    def ahp2(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "ahp2 یک یا دو ورودی می‌خواهد: [scores, info] = "
                "ahp2(criteriaMatrix, {altMatrix1, altMatrix2, ...})")
        criteria = pairwise(a[0], "ماتریس معیارها")
        cw, clam, cci, ccr, cgeo = weights_of(criteria)
        # Most inconsistent judgment of the criteria matrix.
        n = criteria.shape[0]
        worst_pair = np.array([[0.0, 0.0]])
        worst_dev = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                dev = abs(np.log(criteria[i, j] * cw[j] / cw[i]))
                if dev > worst_dev:
                    worst_dev = float(dev)
                    worst_pair = np.array([[i + 1.0, j + 1.0]])
        if len(a) == 1:
            fields = ["weights", "lambdaMax", "CI", "CR",
                      "geometricWeights", "worstPair", "worstDeviation",
                      "isConsistent"]
            row = {
                "weights": cw.reshape(-1, 1),
                "lambdaMax": np.array([[clam]]),
                "CI": np.array([[cci]]),
                "CR": np.array([[ccr]]),
                "geometricWeights": cgeo.reshape(-1, 1),
                "worstPair": worst_pair,
                "worstDeviation": np.array([[worst_dev]]),
                "isConsistent": H["logical_scalar"](ccr < 0.1),
            }
            return multi_out(it, [cw.reshape(-1, 1),
                                  StructArray(fields, [[row]])])
        # Alternative matrices: cell array or 3-D pages.
        alt_mats = []
        second = a[1]
        if isinstance(second, CellArray):
            flat = [second.data[i][j]
                    for j in range(second.shape[1])
                    for i in range(second.shape[0])]
            alt_mats = [pairwise(m, f"ماتریس گزینه‌های معیار {k + 1}")
                        for k, m in enumerate(flat)]
        else:
            arr = as_array(second)
            if isinstance(arr, np.ndarray) and arr.ndim == 3:
                alt_mats = [pairwise(arr[:, :, k],
                                     f"ماتریس گزینه‌های معیار {k + 1}")
                            for k in range(arr.shape[2])]
            else:
                raise EvalError("ahp2: ورودی دوم سلول‌آرایهٔ ماتریس‌های "
                                "گزینه‌هاست، یکی برای هر معیار، یا "
                                "آرایهٔ سه‌بعدی با یک صفحه برای هر معیار")
        if len(alt_mats) != n:
            raise EvalError("ahp2: برای هر معیار دقیقاً یک ماتریس "
                            "مقایسهٔ گزینه‌ها لازم است")
        m = alt_mats[0].shape[0]
        if any(A.shape[0] != m for A in alt_mats):
            raise EvalError("ahp2: همهٔ ماتریس‌های گزینه‌ها هم‌اندازه‌اند")
        local = np.zeros((m, n))
        crs = np.zeros(n + 1)
        crs[0] = ccr
        for k, A in enumerate(alt_mats):
            w, lam, ci, cr, geo = weights_of(A)
            local[:, k] = w
            crs[k + 1] = cr
        scores = local @ cw
        ranking = np.argsort(-scores, kind="stable") + 1
        fields = ["criteriaWeights", "localWeights", "ranking",
                  "consistencyRatios", "worstPair", "worstDeviation",
                  "isConsistent"]
        row = {
            "criteriaWeights": cw.reshape(-1, 1),
            "localWeights": local,
            "ranking": ranking.astype(float).reshape(1, -1),
            "consistencyRatios": crs.reshape(1, -1),
            "worstPair": worst_pair,
            "worstDeviation": np.array([[worst_dev]]),
            "isConsistent": H["logical_scalar"](np.all(crs < 0.1)),
        }
        return multi_out(it, [scores.reshape(-1, 1),
                              StructArray(fields, [[row]])])

    return {"ahp2": (
        ahp2,
        "[scores, info] = ahp2(criteriaMatrix, {altMatrix1, ...}) یا "
        "[w, info] = ahp2(A)\n"
        "تحلیل سلسله‌مراتبی کامل: وزن معیارها از بردار ویژهٔ اصلی "
        "ماتریس مقایسهٔ زوجی معیارها و وزن محلی گزینه‌ها زیر هر معیار "
        "از ماتریس خودش (سلول‌آرایه یا آرایهٔ سه‌بعدی، یک صفحه برای "
        "هر معیار) ترکیب می‌شود تا امتیاز سراسری گزینه‌ها به دست آید. "
        "info وزن معیارها و وزن‌های محلی، رتبه‌بندی، نسبت ناسازگاری "
        "همهٔ ماتریس‌ها (نخست معیارها)، ناسازگارترین قضاوت ماتریس "
        "معیارها و سازگاری کلی (همهٔ CRها زیر 0.1) را دارد. با یک "
        "ورودی، وزن‌های همان ماتریس و λmax و CI و CR و وزن میانگین "
        "هندسی برمی‌گردد.\n"
        "مثال: [scores, info] = ahp2([1 2; 0.5 1], "
        "{[1 3; 1/3 1], [1 0.5; 2 1]})",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
