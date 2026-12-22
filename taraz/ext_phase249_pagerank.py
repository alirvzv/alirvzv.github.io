"""Phase 249: PageRank of a directed graph by power iteration."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]

    def pagerank(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "pagerank یک یا دو ورودی می‌خواهد: pagerank(A [, damping])")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) \
                or arr.size == 0 or arr.shape[0] != arr.shape[1]:
            raise EvalError(
                "pagerank: A باید ماتریس مجاورت مربعی ناتهی باشد")
        A = np.asarray(arr, dtype=float)
        if not np.all(np.isfinite(A)):
            raise EvalError("pagerank: A نباید نامتناهی باشد")
        if np.any(A < 0):
            raise EvalError(
                "pagerank: درایه‌های A (وزن پیوندها) نمی‌توانند منفی باشند")
        damping = 0.85
        if len(a) == 2:
            d = as_array(a[1])
            if not isinstance(d, np.ndarray) or np.iscomplexobj(d) \
                    or d.size != 1:
                raise EvalError("pagerank: damping باید اسکالر باشد")
            damping = float(np.asarray(d, dtype=float).ravel()[0])
            if not np.isfinite(damping) or not 0 <= damping < 1:
                raise EvalError(
                    "pagerank: damping ضریب میرایی میان 0 و 1 است "
                    "(1 مجاز نیست)")
        n = A.shape[0]
        out_deg = A.sum(axis=1)          # A(i,j): link i -> j
        dangling = out_deg == 0
        # Column-stochastic transition; dangling columns uniform.
        M = np.zeros((n, n))
        nz = ~dangling
        M[:, nz] = (A[nz, :] / out_deg[nz][:, None]).T
        if np.any(dangling):
            M[:, dangling] = 1.0 / n
        teleport = (1.0 - damping) / n
        r = np.full(n, 1.0 / n)
        iterations = 0
        for iterations in range(1, 10001):
            r_new = teleport + damping * (M @ r)
            if np.max(np.abs(r_new - r)) < 1e-13:
                r = r_new
                break
            r = r_new
        else:
            raise EvalError("pagerank: تکرار توانی همگرا نشد")
        r = r / r.sum()
        return multi_out(it, [r.reshape(-1, 1),
                              np.array([[float(iterations)]])])

    help_text = (
        "[r, iterations] = pagerank(A [, damping])\n"
        "رتبهٔ صفحهٔ گراف جهت‌دار: A(i,j) ناصفر یعنی پیوند از i به j "
        "(وزن مجاز است). گره‌های بی‌پیوند خروجی یکنواخت پخش می‌شوند و "
        "damping ضریب میرایی است (پیش‌فرض 0.85). r بردار ستونی رتبه‌ها "
        "با مجموع یک و iterations شمار تکرارهای توانی تا همگرایی است.\n"
        "مثال: r = pagerank([0 1 0; 0 0 1; 1 0 0])")
    return {"pagerank": (pagerank, help_text, (-1, 2),
                         "گراف و بهینه‌سازی")}
