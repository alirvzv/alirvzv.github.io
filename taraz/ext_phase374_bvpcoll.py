"""Phase 374: bvpcoll -- Gauss collocation BVP solver.

bvp4c already exists; this sibling exposes the collocation itself:
two-stage Gauss-Legendre collocation (order 4, A-stable, symplectic)
on a uniform mesh, solved by full Newton with an assembled block
Jacobian (finite-difference df/dy at every stage, analytic block
structure), mesh doubling until the solution stops moving, and a
residual report.  Unknowns are the stage values plus y(a); the
boundary residual bc(ya, yb) = 0 closes the system.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"bvpcoll: {what} باید بردار عددی باشد") \
                from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"bvpcoll: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel().astype(float)

    def scalar(v, what):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"bvpcoll: {what} باید اسکالر باشد") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"bvpcoll: {what} باید متناهی باشد")
        return x

    def call(it, fun, args, what):
        if isinstance(fun, str):
            return it.call_named(fun, args, 1)
        try:
            return it.call_handle(fun, args, 1)
        except AttributeError:
            raise EvalError(f"bvpcoll: {what} دستگیرهٔ تابع (@f) یا "
                            "نام تابع است") from None

    SQ3 = math.sqrt(3.0)
    C = np.array([0.5 - SQ3 / 6.0, 0.5 + SQ3 / 6.0])
    A = np.array([[0.25, 0.25 - SQ3 / 6.0],
                  [0.25 + SQ3 / 6.0, 0.25]])
    B = np.array([0.5, 0.5])

    def bvpcoll(it, a):
        if len(a) < 4:
            raise EvalError("bvpcoll چهار ورودی می‌خواهد: sol = "
                            "bvpcoll(@(x,y) [y(2); -y(1)], @(ya,yb) "
                            "[ya(1); yb(1)-1], [0 pi/2], [0; 1])")
        ode, bc = a[0], a[1]
        interval = vec(a[2], "بازه")
        if len(interval) != 2 or interval[0] == interval[1]:
            raise EvalError("bvpcoll: بازه [a b] با a نابرابر b است")
        lo, hi = float(interval[0]), float(interval[1])
        opts = H["name_value"]("bvpcoll", a[4:],
                               ["Mesh", "RelTol", "MaxMesh"])
        mesh = 16
        if "Mesh" in opts:
            mf = scalar(opts["Mesh"], "Mesh")
            if mf != int(mf) or not 2 <= mf <= 512:
                raise EvalError("bvpcoll: Mesh عدد صحیح 2 تا 512 است")
            mesh = int(mf)
        max_mesh = 256
        if "MaxMesh" in opts:
            mf = scalar(opts["MaxMesh"], "MaxMesh")
            if mf != int(mf) or not mesh <= mf <= 1024:
                raise EvalError("bvpcoll: MaxMesh عدد صحیح میان Mesh "
                                "و 1024 است")
            max_mesh = int(mf)
        rtol = scalar(opts["RelTol"], "RelTol") \
            if "RelTol" in opts else 1e-8
        if rtol <= 0:
            raise EvalError("bvpcoll: RelTol مثبت است")

        # Initial guess: constant vector or handle @(x) y.
        guess_fun = None
        try:
            y_guess = vec(a[3], "حدس")
        except EvalError:
            guess_fun = a[3]
            probe = call(it, guess_fun, [num(lo)], "حدس")
            y_guess = vec(probe, "حدس")
        n = len(y_guess)
        nfev = [0]

        def f(x, y):
            nfev[0] += 1
            out = call(it, ode, [num(x), y.reshape(-1, 1)], "ode")
            try:
                v = np.asarray(H["as_array"](out), dtype=float)
            except Exception:
                raise EvalError("bvpcoll: ode باید بردار عددی "
                                "برگرداند") from None
            if v.size != n or not np.all(np.isfinite(v)):
                raise EvalError("bvpcoll: خروجی ode باید هم‌اندازهٔ "
                                "حدس و متناهی باشد")
            return v.ravel()

        def bc_res(ya, yb):
            out = call(it, bc, [ya.reshape(-1, 1),
                                yb.reshape(-1, 1)], "bc")
            try:
                v = np.asarray(H["as_array"](out), dtype=float)
            except Exception:
                raise EvalError("bvpcoll: bc باید بردار عددی "
                                "برگرداند") from None
            if v.size != n or not np.all(np.isfinite(v)):
                raise EvalError("bvpcoll: bc باید n مانده برگرداند "
                                "(n اندازهٔ دستگاه)")
            return v.ravel()

        def guess_at(x):
            if guess_fun is None:
                return y_guess.copy()
            return vec(call(it, guess_fun, [num(x)], "حدس"), "حدس")

        def solve(m, warm=None):
            """Newton on [y(a); stage values]. Returns x, Y, resid."""
            xs = np.linspace(lo, hi, m + 1)
            h = (hi - lo) / m
            # Unknown vector z: y_a (n), then per element 2 stages.
            if warm is not None:
                wx, wy = warm
                z = np.empty(n + 2 * m * n)
                z[:n] = wy[:, 0]
                for e in range(m):
                    for s in range(2):
                        xq = xs[e] + C[s] * h
                        z[n + (2 * e + s) * n:
                          n + (2 * e + s + 1) * n] = [
                            np.interp(xq, wx, wy[k])
                            for k in range(n)]
            else:
                z = np.empty(n + 2 * m * n)
                z[:n] = guess_at(lo)
                for e in range(m):
                    for s in range(2):
                        z[n + (2 * e + s) * n:
                          n + (2 * e + s + 1) * n] = \
                            guess_at(xs[e] + C[s] * h)

            def unpack(zv):
                stages = zv[n:].reshape(m, 2, n)
                lefts = np.empty((m, n))
                rights = np.empty((m, n))
                left = zv[:n]
                for e in range(m):
                    lefts[e] = left
                    fs = np.array([f(xs[e] + C[s] * h, stages[e, s])
                                   for s in range(2)])
                    left = left + h * (B @ fs)
                    rights[e] = left
                return stages, lefts, rights

            def residual(zv):
                stages, lefts, rights = unpack(zv)
                r = np.empty_like(zv)
                for e in range(m):
                    fs = np.array([f(xs[e] + C[s] * h, stages[e, s])
                                   for s in range(2)])
                    for s in range(2):
                        r[n + (2 * e + s) * n:
                          n + (2 * e + s + 1) * n] = \
                            stages[e, s] - lefts[e] \
                            - h * (A[s] @ fs)
                r[:n] = bc_res(zv[:n], rights[-1])
                return r

            for _ in range(60):
                r = residual(z)
                rn = np.max(np.abs(r))
                if rn < 1e-12:
                    break
                # Block Jacobian: df/dy at each stage by FD, then
                # assemble the (sparse-structured) dense system.
                stages, lefts, rights = unpack(z)
                dfs = np.empty((m, 2, n, n))
                for e in range(m):
                    for s in range(2):
                        xq = xs[e] + C[s] * h
                        f0 = f(xq, stages[e, s])
                        for k in range(n):
                            delta = math.sqrt(2.2e-16) * max(
                                abs(stages[e, s, k]), 1e-6)
                            yp = stages[e, s].copy()
                            yp[k] += delta
                            dfs[e, s, :, k] = \
                                (f(xq, yp) - f0) / delta
                # Sensitivity of each element's right value and of
                # lefts wrt z, propagated element by element.
                size = len(z)
                jac = np.zeros((size, size))
                dleft = np.zeros((n, size))
                dleft[:, :n] = np.eye(n)
                dright_last = None
                for e in range(m):
                    d = np.zeros((n, size))
                    for s in range(2):
                        blk = slice(n + (2 * e + s) * n,
                                    n + (2 * e + s + 1) * n)
                        d += h * B[s] * (dfs[e, s]
                                         @ _sel(size, blk))
                    dright = dleft + d
                    for s in range(2):
                        rows = slice(n + (2 * e + s) * n,
                                     n + (2 * e + s + 1) * n)
                        jac[rows, :] = -dleft
                        for q in range(2):
                            blk = slice(n + (2 * e + q) * n,
                                        n + (2 * e + q + 1) * n)
                            jac[rows, blk] += -h * A[s, q] * dfs[e, q]
                        jac[rows, rows] += np.eye(n)
                    dleft = dright
                    dright_last = dright
                # Boundary rows by FD on bc itself.
                ya, yb = z[:n], rights[-1]
                rbc = bc_res(ya, yb)
                for k in range(n):
                    delta = math.sqrt(2.2e-16) * max(abs(ya[k]), 1e-6)
                    yp = ya.copy()
                    yp[k] += delta
                    jac[:n, k] = (bc_res(yp, yb) - rbc) / delta
                    delta = math.sqrt(2.2e-16) * max(abs(yb[k]), 1e-6)
                    yp = yb.copy()
                    yp[k] += delta
                    jac[:n, :] += np.outer(
                        (bc_res(ya, yp) - rbc) / delta,
                        dright_last[k, :])
                try:
                    dz = np.linalg.solve(jac, -r)
                except np.linalg.LinAlgError:
                    raise EvalError("bvpcoll: ژاکوبین نیوتن تکین شد؛ "
                                    "حدس یا شرایط مرزی را بررسی کن") \
                        from None
                lam = 1.0
                while lam > 1e-4:
                    if np.max(np.abs(residual(z + lam * dz))) < rn:
                        break
                    lam /= 2.0
                z = z + lam * dz
                if np.max(np.abs(lam * dz)) < 1e-13:
                    break
            else:
                raise EvalError("bvpcoll: نیوتن همگرا نشد؛ حدس بهتر "
                                "یا Mesh بزرگ‌تر بده")
            stages, lefts, rights = unpack(z)
            # Output points: mesh nodes and stage points, sorted.
            pts = [(xs[0], z[:n])]
            for e in range(m):
                for s in range(2):
                    pts.append((xs[e] + C[s] * h, stages[e, s]))
                pts.append((xs[e + 1], rights[e]))
            pts.sort(key=lambda p: p[0] if hi > lo else -p[0])
            x_out = np.array([p[0] for p in pts])
            y_out = np.array([p[1] for p in pts]).T
            return x_out, y_out, float(np.max(np.abs(residual(z))))

        def _sel(size, blk):
            mtx = np.zeros((n, size))
            mtx[:, blk] = np.eye(n)
            return mtx

        m = mesh
        x_out, y_out, resid = solve(m)
        while m < max_mesh:
            x2, y2, resid2 = solve(2 * m, warm=(x_out, y_out))
            diff = max(
                np.max(np.abs(
                    np.array([np.interp(x_out, x2, y2[k])
                              for k in range(n)]) - y_out))
                if hi > lo else 0.0, 0.0)
            x_out, y_out, resid, m = x2, y2, resid2, 2 * m
            scale = 1.0 + np.max(np.abs(y_out))
            if diff < rtol * scale:
                break
        yp_out = np.array([f(x_out[i], y_out[:, i])
                           for i in range(len(x_out))]).T
        fields = ["x", "y", "yp", "residual", "mesh", "nfev",
                  "solver"]
        sol = StructArray(fields, [[{
            "x": x_out.reshape(1, -1), "y": y_out, "yp": yp_out,
            "residual": num(resid), "mesh": num(m),
            "nfev": num(nfev[0]), "solver": "GaussCollocation",
        }]])
        info = StructArray(["mesh", "residual", "nfev"], [[{
            "mesh": num(m), "residual": num(resid),
            "nfev": num(nfev[0])}]])
        return multi_out(it, [sol, info])

    return {"bvpcoll": (
        bvpcoll,
        "[sol, info] = bvpcoll(@ode, @bc, [a b], yguess, 'Mesh', "
        "16, 'RelTol', 1e-9)\n"
        "مسئلهٔ مقدار مرزی با هم‌مکانی گاوس–لژاندر دومرحله‌ای "
        "مرتبهٔ ۴ (گونهٔ آشکار bvp4c): نیوتن کامل با ژاکوبین بلوکی، "
        "دوبل‌کردن مش تا پایداری جواب و گزارش مانده. ode دستگیرهٔ "
        "@(x,y) و bc دستگیرهٔ @(ya,yb) با ماندهٔ صفر است؛ حدس بردار "
        "ثابت یا دستگیرهٔ @(x) است. sol ساختاری با x و y و yp "
        "(سطرها مؤلفه‌ها) و residual و mesh است.\n"
        "مثال: sol = bvpcoll(@(x, y) [y(2); -y(1)], @(ya, yb) "
        "[ya(1); yb(1) - 1], [0 pi/2], [0; 1])",
        (-1, 2), "حساب عددی")}
