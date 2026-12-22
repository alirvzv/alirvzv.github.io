"""Phase 463: fdmlaplace -- 2-D Laplace/Poisson by finite differences.

Solves -lap(u) = f on the unit square with the five-point stencil
and constant Dirichlet values on each edge, by one of two iterative
solvers chosen with 'Method':

  'sor'       red-black successive over-relaxation with Young's
              optimal relaxation factor for the rectangular grid.
  'multigrid' geometric V-cycles: weighted-Jacobi smoothing,
              full-weighting restriction, bilinear prolongation,
              exact dense solve on the coarsest grid.  Needs nx and
              ny divisible by a power of two down to a small grid.

f is a scalar, a nodal matrix (ny+1) x (nx+1) with row 1 at y = 0,
or a handle @(x, y) ...  bc = [left right bottom top].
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
                f"fdmlaplace: {what} باید اسکالر حقیقی باشد")
        return float(np.asarray(a, dtype=float).ravel()[0])

    def residual(U, F, hx, hy):
        lap = ((U[1:-1, 2:] - 2 * U[1:-1, 1:-1] + U[1:-1, :-2])
               / hx ** 2
               + (U[2:, 1:-1] - 2 * U[1:-1, 1:-1] + U[:-2, 1:-1])
               / hy ** 2)
        return float(np.max(np.abs(-lap - F[1:-1, 1:-1])))

    def solve_sor(U, F, hx, hy, tol, maxit):
        nx = U.shape[1] - 1
        ny = U.shape[0] - 1
        # Young optimal omega from the Jacobi spectral radius.
        rho = (np.cos(np.pi / nx) / hx ** 2
               + np.cos(np.pi / ny) / hy ** 2) \
            / (1.0 / hx ** 2 + 1.0 / hy ** 2)
        omega = 2.0 / (1.0 + np.sqrt(max(0.0, 1.0 - rho ** 2)))
        ax = 1.0 / hx ** 2
        ay = 1.0 / hy ** 2
        denom = 2.0 * (ax + ay)
        jj, ii = np.mgrid[1:ny, 1:nx]
        red = (ii + jj) % 2 == 0
        iters = 0
        res = residual(U, F, hx, hy)
        while res > tol and iters < maxit:
            for mask in (red, ~red):
                gs = (ax * (U[1:-1, 2:] + U[1:-1, :-2])
                      + ay * (U[2:, 1:-1] + U[:-2, 1:-1])
                      + F[1:-1, 1:-1]) / denom
                inner = U[1:-1, 1:-1]
                inner[mask] += omega * (gs[mask] - inner[mask])
            iters += 1
            if iters % 10 == 0 or iters == maxit:
                res = residual(U, F, hx, hy)
        res = residual(U, F, hx, hy)
        return U, iters, res, omega

    def smooth(U, F, hx, hy, sweeps):
        ax = 1.0 / hx ** 2
        ay = 1.0 / hy ** 2
        denom = 2.0 * (ax + ay)
        for _ in range(sweeps):
            gs = (ax * (U[1:-1, 2:] + U[1:-1, :-2])
                  + ay * (U[2:, 1:-1] + U[:-2, 1:-1])
                  + F[1:-1, 1:-1]) / denom
            U[1:-1, 1:-1] += (2.0 / 3.0) * (gs - U[1:-1, 1:-1])
        return U

    def restrict_full(R):
        # R on the fine grid (interior residual, zero on boundary);
        # full-weighting to the coarse grid, half the resolution.
        # Coarse interior node (j, i) sits on fine node (2j, 2i).
        Rc = (4.0 * R[2:-2:2, 2:-2:2]
              + 2.0 * (R[1:-3:2, 2:-2:2] + R[3:-1:2, 2:-2:2]
                       + R[2:-2:2, 1:-3:2] + R[2:-2:2, 3:-1:2])
              + (R[1:-3:2, 1:-3:2] + R[1:-3:2, 3:-1:2]
                 + R[3:-1:2, 1:-3:2] + R[3:-1:2, 3:-1:2])) / 16.0
        out = np.zeros((R.shape[0] // 2 + 1, R.shape[1] // 2 + 1))
        out[1:-1, 1:-1] = Rc
        return out

    def prolong(Ec):
        # Bilinear interpolation of a coarse-grid correction.
        ny2, nx2 = Ec.shape[0] - 1, Ec.shape[1] - 1
        E = np.zeros((2 * ny2 + 1, 2 * nx2 + 1))
        E[::2, ::2] = Ec
        E[1:-1:2, ::2] = 0.5 * (Ec[:-1, :] + Ec[1:, :])
        E[::2, 1:-1:2] = 0.5 * (Ec[:, :-1] + Ec[:, 1:])
        E[1:-1:2, 1:-1:2] = 0.25 * (Ec[:-1, :-1] + Ec[:-1, 1:]
                                     + Ec[1:, :-1] + Ec[1:, 1:])
        return E

    def vcycle(U, F, hx, hy):
        nx = U.shape[1] - 1
        ny = U.shape[0] - 1
        if nx <= 4 or ny <= 4 or nx % 2 or ny % 2:
            # Coarsest grid: many Jacobi sweeps act as exact solve
            # for these tiny systems; boundary values stay fixed.
            return smooth(U, F, hx, hy, 200)
        U = smooth(U, F, hx, hy, 2)
        R = np.zeros_like(U)
        lap = ((U[1:-1, 2:] - 2 * U[1:-1, 1:-1] + U[1:-1, :-2])
               / hx ** 2
               + (U[2:, 1:-1] - 2 * U[1:-1, 1:-1] + U[:-2, 1:-1])
               / hy ** 2)
        R[1:-1, 1:-1] = F[1:-1, 1:-1] + lap
        Rc = restrict_full(R)
        Ec = np.zeros_like(Rc)
        Ec = vcycle(Ec, Rc, 2 * hx, 2 * hy)
        U = U + prolong(Ec)
        U = smooth(U, F, hx, hy, 2)
        return U

    def solve_mg(U, F, hx, hy, tol, maxit):
        iters = 0
        res = residual(U, F, hx, hy)
        while res > tol and iters < maxit:
            U = vcycle(U, F, hx, hy)
            iters += 1
            res = residual(U, F, hx, hy)
        return U, iters, res, 0.0

    def fdmlaplace(it, a):
        if len(a) < 4 or len(a) % 2 == 1:
            raise EvalError(
                "fdmlaplace چهار ورودی می‌خواهد: [X, Y, U, info] = "
                "fdmlaplace(nx, ny, f, [left right bottom top]) با "
                "گزینه‌های 'Method' و 'Tol' و 'MaxIter'")
        nxf, nyf = scalar(a[0], "nx"), scalar(a[1], "ny")
        if nxf != int(nxf) or nyf != int(nyf) \
                or not 4 <= nxf <= 1024 or not 4 <= nyf <= 1024:
            raise EvalError("fdmlaplace: nx و ny شمار تقسیم‌ها، "
                            "عدد صحیح میان 4 و 1024‌اند")
        nx, ny = int(nxf), int(nyf)
        opts = H["name_value"]("fdmlaplace", a[4:],
                               ["Method", "Tol", "MaxIter"])
        method = opts.get("Method", "sor")
        if not isinstance(method, str) \
                or method.strip().lower() not in ("sor", "multigrid"):
            raise EvalError("fdmlaplace: Method یکی از 'sor' و "
                            "'multigrid' است")
        method = method.strip().lower()
        tol = scalar(opts["Tol"], "Tol") if "Tol" in opts else 1e-10
        if tol <= 0:
            raise EvalError("fdmlaplace: Tol باید مثبت باشد")
        maxit = 100000
        if "MaxIter" in opts:
            mf = scalar(opts["MaxIter"], "MaxIter")
            if mf != int(mf) or mf < 1:
                raise EvalError("fdmlaplace: MaxIter عدد صحیح "
                                "مثبت است")
            maxit = int(mf)
        if method == "multigrid":
            m = nx
            while m % 2 == 0 and m > 4:
                m //= 2
            m2 = ny
            while m2 % 2 == 0 and m2 > 4:
                m2 //= 2
            if m > 4 or m2 > 4:
                raise EvalError(
                    "fdmlaplace: چندشبکه nx و ny را می‌خواهد که با "
                    "نصف‌کردن پیاپی به 4 یا کمتر برسند (مانند 32 "
                    "یا 48)؛ برای شبکهٔ دیگر 'sor' را به کار ببر")

        bca = np.asarray(H["as_array"](a[3]), dtype=float).ravel() \
            if isinstance(a[3], np.ndarray) else None
        if bca is None or bca.size != 4 or not np.all(np.isfinite(bca)):
            raise EvalError("fdmlaplace: bc بردار "
                            "[left right bottom top] است")
        xs = np.linspace(0.0, 1.0, nx + 1)
        ys = np.linspace(0.0, 1.0, ny + 1)
        X, Y = np.meshgrid(xs, ys)
        fv = a[2]
        if isinstance(fv, np.ndarray) or isinstance(fv, (int, float)):
            fa = np.asarray(H["as_array"](fv), dtype=float)
            if fa.size == 1:
                F = np.full((ny + 1, nx + 1), float(fa.ravel()[0]))
            elif fa.shape == (ny + 1, nx + 1):
                F = fa.copy()
            else:
                raise EvalError(
                    "fdmlaplace: f اسکالر، ماتریس گرهی "
                    "(ny+1)x(nx+1)، یا دستگیرهٔ @(x,y) است")
        else:
            F = np.empty((ny + 1, nx + 1))
            for j in range(ny + 1):
                for i in range(nx + 1):
                    try:
                        if isinstance(fv, str):
                            out = it.call_named(
                                fv, [np.array([[xs[i]]]),
                                     np.array([[ys[j]]])], 1)
                        else:
                            out = it.call_handle(
                                fv, [np.array([[xs[i]]]),
                                     np.array([[ys[j]]])], 1)
                    except AttributeError:
                        raise EvalError(
                            "fdmlaplace: f اسکالر، ماتریس گرهی، یا "
                            "دستگیرهٔ @(x,y) است") from None
                    F[j, i] = scalar(out, "مقدار f(x,y)")
        if not np.all(np.isfinite(F)):
            raise EvalError("fdmlaplace: f باید متناهی باشد")

        U = np.zeros((ny + 1, nx + 1))
        U[:, 0], U[:, -1] = bca[0], bca[1]
        U[0, :], U[-1, :] = bca[2], bca[3]
        # Corners: average of the two meeting edges.
        U[0, 0] = 0.5 * (bca[0] + bca[2])
        U[0, -1] = 0.5 * (bca[1] + bca[2])
        U[-1, 0] = 0.5 * (bca[0] + bca[3])
        U[-1, -1] = 0.5 * (bca[1] + bca[3])
        U[1:-1, 1:-1] = np.mean(bca)
        hx, hy = 1.0 / nx, 1.0 / ny
        if method == "sor":
            U, iters, res, omega = solve_sor(U, F, hx, hy, tol, maxit)
        else:
            U, iters, res, omega = solve_mg(U, F, hx, hy, tol, maxit)

        fields = ["method", "iterations", "residual", "omega",
                  "converged", "maxU", "minU", "centerU"]
        row = {
            "method": method,
            "iterations": num(iters),
            "residual": num(res),
            "omega": num(omega),
            "converged": H["logical_scalar"](res <= tol),
            "maxU": num(np.max(U)),
            "minU": num(np.min(U)),
            "centerU": num(U[ny // 2, nx // 2]) if nx % 2 == 0
            and ny % 2 == 0 else num(np.nan),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [X, Y, U, info])

    return {"fdmlaplace": (
        fdmlaplace,
        "[X, Y, U, info] = fdmlaplace(nx, ny, f, bc, ...)\n"
        "تفاضل محدود پنج‌نقطه‌ای برای ‎-lap(u) = f‎ روی مربع واحد "
        "با مقادیر مرزی ثابت bc = [left right bottom top]. حل‌گر با "
        "گزینهٔ 'Method' برگزیده می‌شود: 'sor' (پیش‌فرض، فوق‌تخفیف "
        "پیاپی قرمز-سیاه با ضریب بهینهٔ یانگ) یا 'multigrid' "
        "(چرخهٔ V چندشبکهٔ هندسی). f اسکالر، ماتریس گرهی یا "
        "دستگیرهٔ @(x,y) است؛ 'Tol' و 'MaxIter' نیز پذیرفته "
        "می‌شوند. info روش، شمار تکرار، مانده، امگا و همگرایی را "
        "می‌دهد.\n"
        "مثال: [X, Y, U, info] = fdmlaplace(32, 32, 0, [0 0 0 1], "
        "'Method', 'multigrid')",
        (-1, 4), "حساب عددی")}
