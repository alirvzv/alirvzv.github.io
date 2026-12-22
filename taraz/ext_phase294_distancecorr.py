"""Phase 294: distancecorr and partialcorr - dependence measures.

Replacement topic: the requested name 'copularnd' already exists in
mr.BUILTINS.  Distance correlation (Szekely-Rizzo) detects any
dependence, including non-monotone, and is zero iff independent
(population); significance by permutation.  Partial correlation
removes linear effects of conditioning variables, via residuals or
equivalently the precision matrix.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    scalar = H["scalar"]
    StructArray = H["StructArray"]

    def err(msg):
        raise EvalError(msg)

    def num(x):
        return np.array([[float(x)]])

    def real_mat(name, v, what):
        if text_of(v) is not None:
            err(f"{name}: {what} عددی است، نه رشته")
        a = as_array(v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            err(f"{name}: {what} ماتریس دوبعدی ناتهی است")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err(f"{name}: {what} باید حقیقی باشد")
            a = a.real
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            err(f"{name}: {what} باید متناهی باشد (NaN و Inf نه)")
        return a

    def dcov2(X, Y):
        def centred(A):
            G = A @ A.T
            sq = np.diag(G)
            D = np.sqrt(np.maximum(
                sq[:, None] + sq[None, :] - 2 * G, 0.0))
            return D - D.mean(axis=0, keepdims=True) \
                - D.mean(axis=1, keepdims=True) + D.mean()
        A, B = centred(X), centred(Y)
        return float(np.mean(A * B)), float(np.mean(A * A)), \
            float(np.mean(B * B))

    def distancecorr(it, a):
        if len(a) < 2:
            err("distancecorr دو ورودی می‌خواهد: [dcor, dcov, "
                "stats] = distancecorr(x, y)")
        X = real_mat("distancecorr", a[0], "x")
        Y = real_mat("distancecorr", a[1], "y")
        if X.shape[0] != Y.shape[0]:
            err("distancecorr: شمار مشاهده‌های x و y یکی است")
        n = X.shape[0]
        if n < 4:
            err("distancecorr: دست‌کم 4 مشاهده لازم است")
        opts = name_value("distancecorr", list(a[2:]),
                          ["Permutations", "Seed"])
        perms, seed = 999, 0
        if "Permutations" in opts:
            try:
                v = float(scalar(opts["Permutations"]))
            except EvalError:
                err("distancecorr: Permutations عدد صحیح نامنفی است")
            if v != int(v) or v < 0:
                err("distancecorr: Permutations عدد صحیح نامنفی است")
            perms = int(v)
        if "Seed" in opts:
            try:
                v = float(scalar(opts["Seed"]))
            except EvalError:
                err("distancecorr: Seed عدد صحیح است")
            if v != int(v):
                err("distancecorr: Seed عدد صحیح است")
            seed = int(v)
        dxy, dxx, dyy = dcov2(X, Y)
        if dxx <= 0 or dyy <= 0:
            err("distancecorr: یکی از x و y ثابت است")
        dcor = float(np.sqrt(max(dxy, 0.0) / np.sqrt(dxx * dyy)))
        dcov = float(np.sqrt(max(dxy, 0.0)))
        p = float("nan")
        if perms > 0:
            rng = np.random.default_rng(seed)
            count = 0
            for _ in range(perms):
                dp, _, _ = dcov2(X, Y[rng.permutation(n)])
                if dp >= dxy:
                    count += 1
            p = (count + 1) / (perms + 1)
        stats = StructArray(
            ["p", "dvarX", "dvarY", "n", "permutations"],
            [[{"p": num(p), "dvarX": num(np.sqrt(dxx)),
               "dvarY": num(np.sqrt(dyy)), "n": num(n),
               "permutations": num(perms)}]])
        return multi_out(it, [num(dcor), num(dcov), stats])

    def partialcorr(it, a):
        if len(a) == 1:
            # partialcorr(X): full partial correlation matrix.
            X = real_mat("partialcorr", a[0], "X")
            n, p = X.shape
            if p < 2 or n <= p:
                err("partialcorr: X دست‌کم دو ستون و مشاهدهٔ "
                    "بیش از ستون می‌خواهد")
            C = np.cov(X.T)
            try:
                P = np.linalg.inv(C)
            except np.linalg.LinAlgError:
                err("partialcorr: کوواریانس X تکین است")
            d = np.sqrt(np.diag(P))
            R = -P / np.outer(d, d)
            np.fill_diagonal(R, 1.0)
            return multi_out(it, [np.clip(R, -1, 1)])
        if len(a) != 3:
            err("partialcorr یک یا سه ورودی می‌خواهد: "
                "R = partialcorr(X) یا [r, p] = "
                "partialcorr(x, y, Z)")
        x = real_mat("partialcorr", a[0], "x")
        y = real_mat("partialcorr", a[1], "y")
        Z = real_mat("partialcorr", a[2], "Z")
        if min(x.shape) != 1 or min(y.shape) != 1:
            err("partialcorr: x و y بردارند")
        x, y = x.ravel(), y.ravel()
        n = len(x)
        if len(y) != n or Z.shape[0] != n:
            err("partialcorr: طول x و y و سطرهای Z یکی است")
        q = Z.shape[1]
        if n <= q + 2:
            err("partialcorr: مشاهده برای شرطی‌سازی کافی نیست")
        Zd = np.hstack([np.ones((n, 1)), Z])
        bx, *_ = np.linalg.lstsq(Zd, x, rcond=None)
        by, *_ = np.linalg.lstsq(Zd, y, rcond=None)
        rx, ry = x - Zd @ bx, y - Zd @ by
        if rx.std() == 0 or ry.std() == 0:
            err("partialcorr: x یا y پس از حذف اثر Z ثابت است")
        r = float(np.corrcoef(rx, ry)[0, 1])
        dof = n - q - 2
        if abs(r) >= 1:
            p = 0.0
        else:
            t = r * np.sqrt(dof / (1 - r ** 2))
            from scipy.special import betainc
            p = float(betainc(dof / 2.0, 0.5,
                              dof / (dof + t * t)))
        stats = StructArray(
            ["dof", "n", "nConditioning"],
            [[{"dof": num(dof), "n": num(n),
               "nConditioning": num(q)}]])
        return multi_out(it, [num(r), num(p), stats])

    cat = "آمار و احتمال"
    return {
        "distancecorr": (distancecorr,
                         "[dcor, dcov, stats] = distancecorr(x, y, "
                         "'Permutations', 999, 'Seed', 0)\n"
                         "همبستگی فاصله‌ای سکی-ریزّو: هر وابستگی، حتی "
                         "نامونوتون (مانند y=x^2)، را می‌گیرد و در "
                         "جمعیت صفر است اگر و فقط اگر مستقل باشند؛ "
                         "برخلاف پیرسون. x و y می‌توانند چندمتغیره "
                         "باشند (سطر مشاهده). stats.p مقدار احتمال "
                         "جایگشتی است.\n"
                         "مثال: [dcor, dcov, stats] = distancecorr("
                         "[-2; -1; 0; 1; 2; -1.5; 1.5], [4; 1; 0; 1; "
                         "4; 2.25; 2.25])",
                         (-1, 3), cat),
        "partialcorr": (partialcorr,
                        "R = partialcorr(X)  یا  [r, p, stats] = "
                        "partialcorr(x, y, Z)\n"
                        "همبستگی جزئی: با یک ورودی، ماتریس همبستگی "
                        "جزئی همهٔ جفت ستون‌های X (شرطی بر بقیه، از "
                        "ماتریس دقت)؛ با سه ورودی، همبستگی x و y پس "
                        "از حذف اثر خطی Z، با p از توزیع t و "
                        "n-q-2 درجهٔ آزادی.\n"
                        "مثال: [r, p] = partialcorr([1; 2; 3; 4; 5; "
                        "6], [2; 1; 4; 3; 6; 5], [1; 1; 2; 2; 3; 3])",
                        (-1, 3), cat),
    }
