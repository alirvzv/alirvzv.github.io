"""Phase 376: pdepe2 -- 1-D parabolic PDE, finite volume + BDF.

pdepe already exists; this sibling keeps its equation
c u_t = x^-m d/dx(x^m f) + s (m = 0 slab, 1 cylinder, 2 sphere)
but returns a stats/conservation report, accepts the pdefun as a
single [c f s] row (or n-by-3 matrix for systems), eliminates
Dirichlet ends exactly instead of penalising them, applies flux
boundaries p + q f = 0 at the boundary face, and integrates the
conservative finite-volume semi-discretisation with BDF and a
block-tridiagonal Jacobian sparsity pattern.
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
            raise EvalError(f"pdepe2: {what} باید بردار عددی باشد") \
                from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"pdepe2: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel().astype(float)

    def scalar(v, what):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"pdepe2: {what} باید اسکالر باشد") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"pdepe2: {what} باید متناهی باشد")
        return x

    def call(it, fun, args, what):
        if isinstance(fun, str):
            return it.call_named(fun, args, 1)
        try:
            return it.call_handle(fun, args, 1)
        except AttributeError:
            raise EvalError(f"pdepe2: {what} دستگیرهٔ تابع (@f) یا "
                            "نام تابع است") from None

    def pdepe2(it, a):
        if len(a) < 6:
            raise EvalError("pdepe2 شش ورودی می‌خواهد: [sol, info] = "
                            "pdepe2(0, @pdefun, @icfun, @bcfun, "
                            "xmesh, tspan)")
        m_geo = scalar(a[0], "m")
        if m_geo not in (0.0, 1.0, 2.0):
            raise EvalError("pdepe2: m یکی از 0 (تخت)، 1 (استوانه‌ای)"
                            " و 2 (کروی) است")
        pdefun, icfun, bcfun = a[1], a[2], a[3]
        x = vec(a[4], "xmesh")
        tspan = vec(a[5], "tspan")
        if len(x) < 3 or np.any(np.diff(x) <= 0):
            raise EvalError("pdepe2: xmesh صعودی با دست‌کم سه نقطه "
                            "است")
        if len(tspan) < 2 or np.any(np.diff(tspan) <= 0):
            raise EvalError("pdepe2: tspan صعودی با دست‌کم دو نقطه "
                            "است")
        if m_geo > 0 and x[0] < 0:
            raise EvalError("pdepe2: برای m مثبت، x نامنفی است")
        opts = H["name_value"]("pdepe2", a[6:],
                               ["RelTol", "AbsTol"])
        rtol = scalar(opts["RelTol"], "RelTol") \
            if "RelTol" in opts else 1e-7
        atol = scalar(opts["AbsTol"], "AbsTol") \
            if "AbsTol" in opts else 1e-10
        if rtol <= 0 or atol < 0:
            raise EvalError("pdepe2: RelTol مثبت و AbsTol نامنفی است")
        nx = len(x)
        nfev = [0]

        def ic(xq):
            out = call(it, icfun, [num(xq)], "icfun")
            return vec(out, "icfun")

        u0_full = np.array([ic(xq) for xq in x])  # nx x n
        n = u0_full.shape[1]

        def pde(xq, t, u, dudx):
            nfev[0] += 1
            out = call(it, pdefun, [num(xq), num(t),
                                    u.reshape(-1, 1),
                                    dudx.reshape(-1, 1)], "pdefun")
            try:
                v = np.asarray(H["as_array"](out), dtype=float)
            except Exception:
                raise EvalError("pdepe2: pdefun باید [c f s] "
                                "برگرداند") from None
            if v.size != 3 * n or not np.all(np.isfinite(v)):
                raise EvalError("pdepe2: pdefun برای هر مؤلفه "
                                "[c f s] برمی‌گرداند")
            v = v.reshape(n, 3) if v.shape == (n, 3) \
                else v.ravel().reshape(n, 3)
            return v[:, 0], v[:, 1], v[:, 2]

        def bc(t, ul, ur):
            out = call(it, bcfun, [num(x[0]), ul.reshape(-1, 1),
                                   num(x[-1]), ur.reshape(-1, 1),
                                   num(t)], "bcfun")
            try:
                v = np.asarray(H["as_array"](out), dtype=float)
            except Exception:
                raise EvalError("pdepe2: bcfun باید [pl ql pr qr] "
                                "برگرداند") from None
            if v.size != 4 * n or not np.all(np.isfinite(v)):
                raise EvalError("pdepe2: bcfun برای هر مؤلفه "
                                "[pl ql pr qr] برمی‌گرداند")
            v = v.ravel()
            return v[0:n], v[n:2*n], v[2*n:3*n], v[3*n:4*n]

        pl, ql, pr, qr = bc(tspan[0], u0_full[0], u0_full[-1])
        dirichlet_l = np.all(ql == 0)
        dirichlet_r = np.all(qr == 0)
        if np.any(ql == 0) and not dirichlet_l or \
                np.any(qr == 0) and not dirichlet_r:
            raise EvalError("pdepe2: در هر سر یا همهٔ مؤلفه‌ها "
                            "دیریکله‌اند (q=0) یا همه شار")

        def dirichlet_value(t, side, u_other, guess):
            """Solve p(u)=0 componentwise by damped Newton/FD."""
            u = guess.copy()
            for _ in range(50):
                if side == "l":
                    p, _, _, _ = bc(t, u, u_other)
                else:
                    _, _, p, _ = bc(t, u_other, u)
                if np.max(np.abs(p)) < 1e-13:
                    return u
                for k in range(n):
                    delta = math.sqrt(2.2e-16) * max(abs(u[k]), 1e-6)
                    up = u.copy()
                    up[k] += delta
                    if side == "l":
                        pp, _, _, _ = bc(t, up, u_other)
                    else:
                        _, _, pp, _ = bc(t, u_other, up)
                    slope = (pp[k] - p[k]) / delta
                    if slope == 0:
                        raise EvalError("pdepe2: شرط دیریکله "
                                        "p(u)=0 شیب صفر دارد")
                    u[k] -= p[k] / slope
            raise EvalError("pdepe2: حل شرط دیریکله همگرا نشد")

        # Unknown nodes: all except eliminated Dirichlet ends.
        i_lo = 1 if dirichlet_l else 0
        i_hi = nx - 2 if dirichlet_r else nx - 1
        idx = list(range(i_lo, i_hi + 1))
        if not idx:
            raise EvalError("pdepe2: xmesh برای دو سر دیریکله "
                            "بزرگ‌تر لازم دارد")
        faces = 0.5 * (x[:-1] + x[1:])          # interior faces
        # Control-volume weights: integral of x^m over each cell.
        bounds = np.concatenate([[x[0]], faces, [x[-1]]])
        if m_geo == 0:
            vol = np.diff(bounds)
            area = np.ones(nx + 1)
            face_area = np.ones(nx - 1)
        else:
            vol = (bounds[1:] ** (m_geo + 1)
                   - bounds[:-1] ** (m_geo + 1)) / (m_geo + 1)
            area = bounds ** m_geo
            face_area = faces ** m_geo

        def full_state(t, w):
            u = np.empty((nx, n))
            u[idx] = w.reshape(len(idx), n)
            if dirichlet_l:
                other = u[-1] if not dirichlet_r else u0_full[-1]
                u[0] = dirichlet_value(t, "l", other, u0_full[0])
            if dirichlet_r:
                u[-1] = dirichlet_value(t, "r", u[0], u0_full[-1])
            return u

        def rhs(t, w):
            u = full_state(t, w)
            # Face fluxes f at interior faces.
            flux = np.empty((nx - 1, n))
            for i in range(nx - 1):
                dudx = (u[i + 1] - u[i]) / (x[i + 1] - x[i])
                _, flux[i], _ = pde(faces[i], t,
                                    0.5 * (u[i] + u[i + 1]), dudx)
            pl, ql, pr, qr = bc(t, u[0], u[-1])
            # Boundary face fluxes (only used for non-Dirichlet).
            fl = np.where(ql != 0, -pl / np.where(ql == 0, 1, ql), 0)
            fr = np.where(qr != 0, -pr / np.where(qr == 0, 1, qr), 0)
            dudt = np.empty((len(idx), n))
            for row, i in enumerate(idx):
                c, _, s = pde(x[i], t, u[i],
                              (u[min(i + 1, nx - 1)]
                               - u[max(i - 1, 0)])
                              / (x[min(i + 1, nx - 1)]
                                 - x[max(i - 1, 0)]))
                if np.any(c == 0):
                    raise EvalError("pdepe2: مؤلفهٔ c=0 (بیضوی) "
                                    "پشتیبانی نمی‌شود")
                f_right = flux[i] if i < nx - 1 else fr
                f_left = flux[i - 1] if i > 0 else fl
                a_right = face_area[i] if i < nx - 1 else area[-1]
                a_left = face_area[i - 1] if i > 0 else area[0]
                dudt[row] = (a_right * f_right - a_left * f_left) \
                    / vol[i] + s
                dudt[row] = dudt[row] / c
            return dudt.ravel()

        w0 = u0_full[idx].ravel()
        # Block-tridiagonal sparsity for the BDF Jacobian.
        from scipy import sparse
        from scipy.integrate import solve_ivp
        nw = len(w0)
        pattern = sparse.lil_matrix((nw, nw))
        for row, i in enumerate(idx):
            for j in (i - 1, i, i + 1):
                if j in idx:
                    c0 = idx.index(j) * n
                    pattern[row*n:(row+1)*n, c0:c0+n] = 1
        sol = solve_ivp(rhs, (tspan[0], tspan[-1]), w0, method="BDF",
                        t_eval=tspan, rtol=rtol, atol=atol,
                        jac_sparsity=pattern.tocsr())
        if not sol.success:
            raise EvalError("pdepe2: انتگرال‌گیری ناتمام ماند: "
                            + str(sol.message))
        out = np.empty((len(tspan), nx, n))
        for k in range(len(tspan)):
            out[k] = full_state(tspan[k], sol.y[:, k])
        # Conserved quantity per component: int x^m u dx.
        mass = np.array([np.sum(vol[:, None] * out[k], axis=0)
                         for k in range(len(tspan))])
        fields = ["mass", "nfev", "nsteps", "solver"]
        info = StructArray(fields, [[{
            "mass": mass, "nfev": num(nfev[0]),
            "nsteps": num(len(sol.t)), "solver": "FV-BDF",
        }]])
        return multi_out(it, [out, info])

    return {"pdepe2": (
        pdepe2,
        "[sol, info] = pdepe2(m, @pdefun, @icfun, @bcfun, xmesh, "
        "tspan, 'RelTol', 1e-9)\n"
        "معادلهٔ سهموی یک‌بعدی c*u_t = x^(-m)*d/dx(x^m*f) + s با "
        "m برابر 0 تخت، 1 استوانه‌ای، 2 کروی (گونهٔ قوی‌تر pdepe): "
        "حجم محدود محافظه‌کار و BDF با الگوی تنکی ژاکوبین، سر "
        "دیریکله دقیقاً حذف و شرط شار p+q*f=0 روی وجه مرزی اعمال "
        "می‌شود. pdefun(x,t,u,DuDx) سطر [c f s]، icfun(x) مقدار "
        "آغازین و bcfun(xl,ul,xr,ur,t) بردار [pl ql pr qr] "
        "برمی‌گرداند؛ sol اندازهٔ length(tspan) در length(xmesh) در "
        "n است و info.mass انتگرال x^m*u در هر زمان است.\n"
        "مثال: [sol, info] = pdepe2(0, @(x,t,u,d) [1 d 0], "
        "@(x) sin(pi*x), @(xl,ul,xr,ur,t) [ul 0 ur 0], "
        "linspace(0,1,21), [0 0.1])",
        (-1, 2), "حساب عددی")}
