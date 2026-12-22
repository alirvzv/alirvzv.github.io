"""Phase 464: spectralmethod -- Chebyshev collocation for a BVP.

Solves u'' + p(x) u' + q(x) u = f(x) on [a, b] with Dirichlet
values u(a) = ua, u(b) = ub, by Chebyshev-Gauss-Lobatto collocation
(Trefethen's differentiation matrix) mapped from [-1, 1] to [a, b].
For smooth solutions the error decays spectrally, so n = 16..64
typically reaches near machine precision.  p, q and f may each be a
scalar, a vector of values at the returned nodes (length n+1,
ascending x), or a function handle.  info carries the collocation
residual and the Chebyshev coefficient tail as a resolution check.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def scalar(v, what):
        a = H["as_array"](v) if not isinstance(v, str) else None
        if a is None or not isinstance(a, np.ndarray) or a.size != 1 \
                or np.iscomplexobj(a):
            raise EvalError(
                f"spectralmethod: {what} باید اسکالر حقیقی باشد")
        return float(np.asarray(a, dtype=float).ravel()[0])

    def nodal(it, v, x, what):
        n1 = len(x)
        if isinstance(v, np.ndarray) or isinstance(v, (int, float)):
            a = np.asarray(H["as_array"](v), dtype=float)
            if a.size == 1:
                return np.full(n1, float(a.ravel()[0]))
            if a.size == n1 and not np.iscomplexobj(a):
                return a.ravel().astype(float)
            raise EvalError(
                f"spectralmethod: {what} اسکالر، بردار گرهی به طول "
                "n+1، یا دستگیرهٔ تابع است")
        vals = np.empty(n1)
        for i, xi in enumerate(x):
            try:
                if isinstance(v, str):
                    out = it.call_named(v, [np.array([[xi]])], 1)
                else:
                    out = it.call_handle(v, [np.array([[xi]])], 1)
            except AttributeError:
                raise EvalError(
                    f"spectralmethod: {what} اسکالر، بردار گرهی، یا "
                    "دستگیرهٔ @(x) است") from None
            vals[i] = scalar(out, f"مقدار {what}(x)")
        return vals

    def cheb(n):
        """Trefethen cheb: nodes x_j = cos(pi j/n), j=0..n (descending
        from 1 to -1) and the differentiation matrix on [-1, 1]."""
        if n == 0:
            return np.zeros((1, 1)), np.ones(1)
        j = np.arange(n + 1)
        x = np.cos(np.pi * j / n)
        c = np.ones(n + 1)
        c[0] = c[-1] = 2.0
        c = c * (-1.0) ** j
        X = np.tile(x, (n + 1, 1))
        dX = X.T - X  # dX[i, j] = x_i - x_j
        D = np.outer(c, 1.0 / c) / (dX + np.eye(n + 1))
        D = D - np.diag(np.sum(D, axis=1))  # negative-sum trick
        return D, x

    def spectralmethod(it, a):
        if len(a) != 8:
            raise EvalError(
                "spectralmethod هشت ورودی می‌خواهد: [x, u, info] = "
                "spectralmethod(n, p, q, f, a, b, ua, ub) برای "
                "u'' + p u' + q u = f")
        nf = scalar(a[0], "n")
        if nf != int(nf) or not 4 <= nf <= 512:
            raise EvalError("spectralmethod: n درجهٔ چندجمله‌ای، "
                            "عدد صحیح میان 4 و 512 است")
        n = int(nf)
        lo, hi = scalar(a[4], "a"), scalar(a[5], "b")
        if not hi > lo:
            raise EvalError("spectralmethod: باید b بزرگ‌تر از a باشد")
        ua, ub = scalar(a[6], "ua"), scalar(a[7], "ub")

        D, t = cheb(n)             # t descending 1 .. -1
        scale = 2.0 / (hi - lo)    # d/dx = scale * d/dt
        x_desc = 0.5 * (hi + lo) + 0.5 * (hi - lo) * t
        x = x_desc[::-1].copy()    # ascending, for the caller
        pv = nodal(it, a[1], x, "p")[::-1]
        qv = nodal(it, a[2], x, "q")[::-1]
        fv = nodal(it, a[3], x, "f")[::-1]
        for name, v in (("p", pv), ("q", qv), ("f", fv)):
            if not np.all(np.isfinite(v)):
                raise EvalError(
                    f"spectralmethod: {name} باید متناهی باشد")

        D1 = scale * D
        D2 = D1 @ D1
        A = D2 + np.diag(pv) @ D1 + np.diag(qv)
        rhs = fv.copy()
        # Dirichlet rows: node 0 is x = b, node n is x = a.
        A[0, :] = 0.0
        A[0, 0] = 1.0
        rhs[0] = ub
        A[-1, :] = 0.0
        A[-1, -1] = 1.0
        rhs[-1] = ua
        try:
            u_desc = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            raise EvalError(
                "spectralmethod: دستگاه هم‌مکانی تکین شد؛ n یا "
                "ضرایب را وارسی کن") from None
        if not np.all(np.isfinite(u_desc)):
            raise EvalError("spectralmethod: حل دستگاه ناکام ماند")

        # Interior collocation residual with the original operator.
        res_vec = (D2 @ u_desc + pv * (D1 @ u_desc)
                   + qv * u_desc - fv)
        residual = float(np.max(np.abs(res_vec[1:-1])))
        # Chebyshev coefficient tail: values -> coefficients by the
        # discrete cosine transform on the Lobatto grid.
        j = np.arange(n + 1)
        coef = (2.0 / n) * np.cos(np.outer(j, np.pi * j / n)) \
            @ (u_desc * np.where((j == 0) | (j == n), 0.5, 1.0))
        coef[0] *= 0.5
        coef[-1] *= 0.5
        tail = float(np.max(np.abs(coef[-3:])))

        u = u_desc[::-1].copy()
        fields = ["n", "residual", "coefTail", "maxU", "minU"]
        row = {
            "n": num(n),
            "residual": num(residual),
            "coefTail": num(tail),
            "maxU": num(np.max(u)),
            "minU": num(np.min(u)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [x.reshape(-1, 1), u.reshape(-1, 1),
                              info])

    return {"spectralmethod": (
        spectralmethod,
        "[x, u, info] = spectralmethod(n, p, q, f, a, b, ua, ub)\n"
        "هم‌مکانی چبیشف برای u'' + p(x) u' + q(x) u = f(x) روی [a,b] "
        "با u(a)=ua و u(b)=ub؛ n درجهٔ چندجمله‌ای است و برای "
        "جواب‌های هموار خطا با نرخ طیفی فرو می‌نشیند. p و q و f هر "
        "یک اسکالر، بردار مقادیر در گره‌های خروجی (صعودی، طول "
        "n+1)، یا دستگیرهٔ @(x) هستند. info ماندهٔ هم‌مکانی و دُم "
        "ضرایب چبیشف را برای وارسی کفایت n می‌دهد.\n"
        "مثال: [x, u, info] = spectralmethod(24, 0, 0, "
        "@(t) -pi^2*sin(pi*t), 0, 1, 0, 0)",
        (8, 3), "حساب عددی")}
