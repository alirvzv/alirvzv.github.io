"""Phase 461: fem1d -- one-dimensional finite elements.

Solves -(k(x) u')' + c(x) u = f(x) on [a, b] with Dirichlet values
u(a) = ua, u(b) = ub, using piecewise-linear (P1) elements on a
uniform mesh of n elements.  k, c and f may each be a scalar, a
vector of nodal values (length n+1), or a function handle evaluated
at the nodes.  Element matrices use the element average of the
nodal coefficients, which keeps the scheme second-order accurate
for smooth data and nodally exact for -u'' = const.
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
            raise EvalError(f"fem1d: {what} باید اسکالر حقیقی باشد")
        return float(np.asarray(a, dtype=float).ravel()[0])

    def nodal(it, v, x, what):
        """Coefficient as nodal values: scalar, vector, or handle."""
        n1 = len(x)
        if isinstance(v, np.ndarray) or isinstance(v, (int, float)):
            a = np.asarray(H["as_array"](v), dtype=float)
            if a.size == 1:
                return np.full(n1, float(a.ravel()[0]))
            if a.size == n1 and not np.iscomplexobj(a):
                return a.ravel().astype(float)
            raise EvalError(
                f"fem1d: {what} اسکالر، بردار گرهی به طول n+1، "
                "یا دستگیرهٔ تابع است")
        vals = np.empty(n1)
        for i, xi in enumerate(x):
            try:
                if isinstance(v, str):
                    out = it.call_named(v, [np.array([[xi]])], 1)
                else:
                    out = it.call_handle(v, [np.array([[xi]])], 1)
            except AttributeError:
                raise EvalError(
                    f"fem1d: {what} اسکالر، بردار گرهی، یا "
                    "دستگیرهٔ تابع @(x) ... است") from None
            vals[i] = scalar(out, f"مقدار {what}(x)")
        return vals

    def fem1d(it, a):
        if len(a) != 8:
            raise EvalError(
                "fem1d هشت ورودی می‌خواهد: "
                "[x, u, info] = fem1d(a, b, n, k, c, f, ua, ub) "
                "برای -(k u')' + c u = f با u(a)=ua و u(b)=ub")
        lo = scalar(a[0], "a")
        hi = scalar(a[1], "b")
        nf = scalar(a[2], "n")
        if not hi > lo:
            raise EvalError("fem1d: باید b بزرگ‌تر از a باشد")
        if nf != int(nf) or not 2 <= nf <= 200000:
            raise EvalError("fem1d: n شمار المان‌ها، عدد صحیح "
                            "میان 2 و 200000 است")
        n = int(nf)
        ua = scalar(a[6], "ua")
        ub = scalar(a[7], "ub")
        x = np.linspace(lo, hi, n + 1)
        h = (hi - lo) / n
        kv = nodal(it, a[3], x, "k")
        cv = nodal(it, a[4], x, "c")
        fv = nodal(it, a[5], x, "f")
        if not np.all(np.isfinite(kv)) or np.any(kv <= 0):
            raise EvalError("fem1d: k باید در همهٔ گره‌ها مثبت و "
                            "متناهی باشد")
        if not np.all(np.isfinite(cv)) or np.any(cv < 0):
            raise EvalError("fem1d: c باید نامنفی و متناهی باشد")
        if not np.all(np.isfinite(fv)):
            raise EvalError("fem1d: f باید متناهی باشد")

        # Tridiagonal assembly: diag d, off-diagonal e (symmetric).
        ke = 0.5 * (kv[:-1] + kv[1:]) / h          # stiffness scale
        ce = 0.5 * (cv[:-1] + cv[1:]) * h / 6.0    # reaction scale
        fe = 0.5 * (fv[:-1] + fv[1:]) * h / 2.0    # load per node
        d = np.zeros(n + 1)
        e = np.zeros(n)
        rhs = np.zeros(n + 1)
        d[:-1] += ke + 2.0 * ce
        d[1:] += ke + 2.0 * ce
        e += -ke + ce
        rhs[:-1] += fe
        rhs[1:] += fe

        # Dirichlet rows; interior solved by the Thomas algorithm.
        u = np.empty(n + 1)
        u[0], u[-1] = ua, ub
        if n > 1:
            di = d[1:-1].copy()
            ri = rhs[1:-1].copy()
            ri[0] -= e[0] * ua
            ri[-1] -= e[-1] * ub
            ei = e[1:-1]  # coupling between interior nodes
            m = len(di)
            cp = np.empty(max(m - 1, 0))
            dp = np.empty(m)
            denom = di[0]
            if denom == 0:
                raise EvalError("fem1d: ماتریس سختی تکین شد")
            if m > 1:
                cp[0] = ei[0] / denom
            dp[0] = ri[0] / denom
            for i in range(1, m):
                denom = di[i] - ei[i - 1] * cp[i - 1]
                if denom == 0:
                    raise EvalError("fem1d: ماتریس سختی تکین شد")
                if i < m - 1:
                    cp[i] = ei[i] / denom
                dp[i] = (ri[i] - ei[i - 1] * dp[i - 1]) / denom
            sol = np.empty(m)
            sol[-1] = dp[-1]
            for i in range(m - 2, -1, -1):
                sol[i] = dp[i] - cp[i] * sol[i + 1]
            u[1:-1] = sol

        # Element fluxes q = -k u' (constant per element) and the
        # discrete energy u'Ku of the full system.
        flux = -0.5 * (kv[:-1] + kv[1:]) * np.diff(u) / h
        energy = float(np.sum(d * u * u) + 2.0 * np.sum(e * u[:-1]
                                                         * u[1:]))
        fields = ["h", "nElements", "nNodes", "maxU", "minU",
                  "fluxLeft", "fluxRight", "energy"]
        row = {
            "h": num(h),
            "nElements": num(n),
            "nNodes": num(n + 1),
            "maxU": num(np.max(u)),
            "minU": num(np.min(u)),
            "fluxLeft": num(flux[0]),
            "fluxRight": num(flux[-1]),
            "energy": num(energy),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [x.reshape(-1, 1), u.reshape(-1, 1),
                              info])

    return {"fem1d": (
        fem1d,
        "[x, u, info] = fem1d(a, b, n, k, c, f, ua, ub)\n"
        "المان محدود خطی یک‌بعدی برای -(k u')' + c u = f روی [a,b] "
        "با شرط مرزی دیریکله u(a)=ua و u(b)=ub و n المان یکنواخت. "
        "k و c و f هر یک اسکالر، بردار مقادیر گرهی به طول n+1، یا "
        "دستگیرهٔ تابع @(x) ... هستند. info شامل گام h، شمار گره و "
        "المان، بیشینه و کمینهٔ u، شار ‎-k u'‎ در دو سر و انرژی "
        "گسسته است.\n"
        "مثال: [x, u, info] = fem1d(0, 1, 50, 1, 0, 2, 0, 0)",
        (8, 3), "حساب عددی")}
