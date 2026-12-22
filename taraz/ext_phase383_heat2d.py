"""Phase 383: heat2d -- 2-D heat equation by ADI.

u_t = alpha (u_xx + u_yy) + s(x,y,t) on a rectangle, Peaceman-
Rachford alternating-direction implicit splitting (unconditionally
stable, second order in space and time), tridiagonal Thomas solves
along each direction, Dirichlet boundaries (constant or handle
@(x,y,t)) or insulated Neumann edges, and an optional source
handle.  Returns the final field plus, with 'Snapshots', fields at
requested times.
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
            raise EvalError(f"heat2d: {what} باید بردار عددی باشد") \
                from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"heat2d: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel().astype(float)

    def scalar(v, what):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"heat2d: {what} باید اسکالر باشد") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"heat2d: {what} باید متناهی باشد")
        return x

    def call(it, fun, args, what):
        if isinstance(fun, str):
            return it.call_named(fun, args, 1)
        try:
            return it.call_handle(fun, args, 1)
        except AttributeError:
            raise EvalError(f"heat2d: {what} دستگیرهٔ تابع (@f) یا "
                            "نام تابع است") from None

    def thomas(a_sub, b_diag, c_sup, d):
        """Solve tridiagonal systems for many right-hand sides.

        a_sub/b_diag/c_sup are scalars (constant coefficients);
        d is (m, k)."""
        m = d.shape[0]
        cp = np.empty(m)
        dp = np.empty_like(d)
        denom = b_diag
        cp[0] = c_sup / denom
        dp[0] = d[0] / denom
        for i in range(1, m):
            denom = b_diag - a_sub * cp[i - 1]
            cp[i] = c_sup / denom if i < m - 1 else 0.0
            dp[i] = (d[i] - a_sub * dp[i - 1]) / denom
        x = np.empty_like(d)
        x[-1] = dp[-1]
        for i in range(m - 2, -1, -1):
            x[i] = dp[i] - cp[i] * x[i + 1]
        return x

    def heat2d(it, a):
        if len(a) < 8:
            raise EvalError("heat2d هشت ورودی می‌خواهد: [x, y, U, "
                            "info] = heat2d(alpha, [0 1], [0 1], "
                            "41, 41, 0.1, 0.001, @(x,y) "
                            "sin(pi*x)*sin(pi*y))")
        alpha = scalar(a[0], "alpha")
        if alpha <= 0:
            raise EvalError("heat2d: alpha (پخشایی) مثبت است")
        xr = vec(a[1], "xrange")
        yr = vec(a[2], "yrange")
        if len(xr) != 2 or xr[1] <= xr[0] or len(yr) != 2 \
                or yr[1] <= yr[0]:
            raise EvalError("heat2d: بازه‌ها [min max] صعودی‌اند")
        nx = scalar(a[3], "nx")
        ny = scalar(a[4], "ny")
        if nx != int(nx) or ny != int(ny) or nx < 3 or ny < 3 \
                or nx > 2000 or ny > 2000:
            raise EvalError("heat2d: nx و ny عدد صحیح 3 تا 2000‌اند")
        nx, ny = int(nx), int(ny)
        tfinal = scalar(a[5], "tfinal")
        dt_req = scalar(a[6], "dt")
        if tfinal <= 0 or dt_req <= 0:
            raise EvalError("heat2d: tfinal و dt مثبت‌اند")
        nsteps = int(math.ceil(tfinal / dt_req - 1e-12))
        if nsteps > 200000:
            raise EvalError("heat2d: شمار گام از 200000 گذشت")
        dt = tfinal / nsteps
        opts = H["name_value"]("heat2d", a[8:],
                               ["BC", "Source", "Snapshots"])
        bc_kind = "dirichlet"
        bc_value = 0.0
        bc_fun = None
        if "BC" in opts:
            bv = opts["BC"]
            text = H["text_of"](bv)
            if text is not None:
                if text.strip().lower() not in ("neumann",
                                                "insulated"):
                    raise EvalError("heat2d: BC یا عدد، یا دستگیرهٔ "
                                    "@(x,y,t)، یا 'neumann' است")
                bc_kind = "neumann"
            else:
                try:
                    bc_value = scalar(bv, "BC")
                except EvalError:
                    bc_fun = bv
        source_fun = opts.get("Source")
        snapshots = None
        if "Snapshots" in opts:
            snapshots = vec(opts["Snapshots"], "Snapshots")
            if np.any(snapshots <= 0) or np.any(snapshots > tfinal):
                raise EvalError("heat2d: Snapshots در (0, tfinal] "
                                "است")
        x = np.linspace(xr[0], xr[1], nx)
        y = np.linspace(yr[0], yr[1], ny)
        dx = x[1] - x[0]
        dy = y[1] - y[0]
        rx = alpha * dt / (2 * dx * dx)
        ry = alpha * dt / (2 * dy * dy)

        def field_at(fun, t, what):
            out = np.empty((ny, nx))
            for j in range(ny):
                for i in range(nx):
                    args = [num(x[i]), num(y[j])]
                    if what in ("bc", "source"):
                        args.append(num(t))
                    v = call(it, fun, args, what)
                    try:
                        arr = np.asarray(H["as_array"](v),
                                         dtype=float)
                    except Exception:
                        raise EvalError(f"heat2d: {what} باید اسکالر"
                                        " برگرداند") from None
                    if arr.size != 1 or not np.isfinite(
                            arr.ravel()[0]):
                        raise EvalError(f"heat2d: {what} باید اسکالر"
                                        " متناهی برگرداند")
                    out[j, i] = arr.ravel()[0]
            return out

        # Initial condition: handle @(x,y) or matrix ny x nx.
        try:
            u = np.asarray(H["as_array"](a[7]), dtype=float)
            if u.shape != (ny, nx):
                raise EvalError("heat2d: ماتریس آغازین ny در nx است")
            u = u.copy()
        except EvalError:
            u = field_at(a[7], 0.0, "ic")

        def apply_bc(uu, t):
            if bc_kind == "neumann":
                uu[0, :] = uu[1, :]
                uu[-1, :] = uu[-2, :]
                uu[:, 0] = uu[:, 1]
                uu[:, -1] = uu[:, -2]
            elif bc_fun is not None:
                b = field_at(bc_fun, t, "bc")
                uu[0, :] = b[0, :]
                uu[-1, :] = b[-1, :]
                uu[:, 0] = b[:, 0]
                uu[:, -1] = b[:, -1]
            else:
                uu[0, :] = bc_value
                uu[-1, :] = bc_value
                uu[:, 0] = bc_value
                uu[:, -1] = bc_value
            return uu

        u = apply_bc(u, 0.0)
        snap_out = []
        snap_idx = 0
        snap_steps = []
        if snapshots is not None:
            snap_steps = [int(round(s / dt)) for s in snapshots]
        for step in range(1, nsteps + 1):
            t = step * dt
            src = field_at(source_fun, t - dt / 2, "source") \
                if source_fun is not None else 0.0
            # Half step: implicit in x, explicit in y.
            rhs = u.copy()
            rhs[1:-1, 1:-1] = (
                u[1:-1, 1:-1]
                + ry * (u[:-2, 1:-1] - 2 * u[1:-1, 1:-1]
                        + u[2:, 1:-1]))
            if source_fun is not None:
                rhs = rhs + 0.5 * dt * src
            # Boundary contributions for the x-sweep.
            rhs[1:-1, 1] += rx * u[1:-1, 0]
            rhs[1:-1, -2] += rx * u[1:-1, -1]
            half = u.copy()
            half[1:-1, 1:-1] = thomas(
                -rx, 1 + 2 * rx, -rx, rhs[1:-1, 1:-1].T).T
            half = apply_bc(half, t - dt / 2)
            # Half step: implicit in y, explicit in x.
            rhs2 = half.copy()
            rhs2[1:-1, 1:-1] = (
                half[1:-1, 1:-1]
                + rx * (half[1:-1, :-2] - 2 * half[1:-1, 1:-1]
                        + half[1:-1, 2:]))
            if source_fun is not None:
                rhs2 = rhs2 + 0.5 * dt * src
            rhs2[1, 1:-1] += ry * half[0, 1:-1]
            rhs2[-2, 1:-1] += ry * half[-1, 1:-1]
            u_new = half.copy()
            u_new[1:-1, 1:-1] = thomas(
                -ry, 1 + 2 * ry, -ry, rhs2[1:-1, 1:-1])
            u = apply_bc(u_new, t)
            if snap_idx < len(snap_steps) \
                    and step == snap_steps[snap_idx]:
                snap_out.append(u.copy())
                snap_idx += 1
        fields = ["nsteps", "dt", "maxU", "minU", "snapshots",
                  "solver"]
        info = StructArray(fields, [[{
            "nsteps": num(nsteps), "dt": num(dt),
            "maxU": num(np.max(u)), "minU": num(np.min(u)),
            "snapshots": np.array(snap_out) if snap_out
            else np.empty((0, ny, nx)),
            "solver": "ADI",
        }]])
        return multi_out(it, [x.reshape(1, -1), y.reshape(1, -1),
                              u, info])

    return {"heat2d": (
        heat2d,
        "[x, y, U, info] = heat2d(alpha, xrange, yrange, nx, ny, "
        "tfinal, dt, @ic, 'BC', 0, 'Source', @s)\n"
        "معادلهٔ گرمای دوبعدی u_t = alpha*(u_xx+u_yy) + s با روش "
        "ADI پیسمن–راکفورد (بی‌قید پایدار، مرتبهٔ ۲ در مکان و "
        "زمان) و حل سه‌قطری Thomas در هر جهت. ic دستگیرهٔ @(x,y) یا "
        "ماتریس ny در nx است؛ BC عدد ثابت، دستگیرهٔ @(x,y,t) یا "
        "'neumann' (عایق) است و U میدان نهایی با سطرهای y است.\n"
        "مثال: [x, y, U] = heat2d(0.1, [0 1], [0 1], 41, 41, 0.1, "
        "0.001, @(x, y) sin(pi*x)*sin(pi*y))",
        (-1, 4), "حساب عددی")}
