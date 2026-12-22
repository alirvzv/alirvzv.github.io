"""Phase 385: burgers -- viscous Burgers equation with shocks.

u_t + u u_x = nu u_xx by a conservative finite-volume scheme:
Godunov flux for the inviscid part (exact Riemann solver, so
shocks move at the Rankine-Hugoniot speed and rarefactions fan
correctly), centred diffusion, SSP-RK2 time stepping, and an
adaptive substep from the CFL + diffusion limits.  Periodic or
Dirichlet boundaries; nu = 0 gives the inviscid shock problem.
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
            raise EvalError(f"burgers: {what} باید بردار عددی باشد") \
                from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"burgers: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel().astype(float)

    def scalar(v, what):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"burgers: {what} باید اسکالر باشد") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"burgers: {what} باید متناهی باشد")
        return x

    def call(it, fun, args, what):
        if isinstance(fun, str):
            return it.call_named(fun, args, 1)
        try:
            return it.call_handle(fun, args, 1)
        except AttributeError:
            raise EvalError(f"burgers: {what} دستگیرهٔ تابع (@f) یا "
                            "نام تابع است") from None

    def burgers(it, a):
        if len(a) < 5:
            raise EvalError("burgers پنج ورودی می‌خواهد: [x, t, U, "
                            "info] = burgers(nu, [0 1], 400, 0.5, "
                            "@(x) sin(2*pi*x))")
        nu = scalar(a[0], "nu")
        if nu < 0:
            raise EvalError("burgers: گرانروی nu نامنفی است")
        xr = vec(a[1], "xrange")
        if len(xr) != 2 or xr[1] <= xr[0]:
            raise EvalError("burgers: بازه [xmin xmax] صعودی است")
        nx = scalar(a[2], "nx")
        if nx != int(nx) or not 8 <= nx <= 100000:
            raise EvalError("burgers: nx عدد صحیح 8 تا 100000 است")
        nx = int(nx)
        tfinal = scalar(a[3], "tfinal")
        if tfinal <= 0:
            raise EvalError("burgers: tfinal مثبت است")
        opts = H["name_value"]("burgers", a[5:],
                               ["BC", "Snapshots", "CFL"])
        bc = "periodic"
        bc_vals = None
        if "BC" in opts:
            text = H["text_of"](opts["BC"])
            if text is not None:
                if text.strip().lower() not in ("periodic",
                                                "dirichlet"):
                    raise EvalError("burgers: BC یکی از 'periodic' و "
                                    "'dirichlet' یا بردار [uL uR] "
                                    "است")
                bc = text.strip().lower()
                bc_vals = np.array([0.0, 0.0])
            else:
                bc_vals = vec(opts["BC"], "BC")
                if len(bc_vals) != 2:
                    raise EvalError("burgers: BC دیریکله بردار "
                                    "[uL uR] است")
                bc = "dirichlet"
        cfl = scalar(opts["CFL"], "CFL") if "CFL" in opts else 0.45
        if not 0 < cfl <= 1:
            raise EvalError("burgers: CFL میان 0 و 1 است")
        snapshots = None
        if "Snapshots" in opts:
            snapshots = vec(opts["Snapshots"], "Snapshots")
            if np.any(snapshots < 0) or np.any(snapshots > tfinal):
                raise EvalError("burgers: Snapshots در [0, tfinal] "
                                "است")
        dx = (xr[1] - xr[0]) / nx
        x = xr[0] + (np.arange(nx) + 0.5) * dx  # cell centres

        def initial(fun):
            try:
                v = np.asarray(H["as_array"](fun), dtype=float)
                if v.size == nx:
                    return v.ravel().astype(float).copy()
                raise EvalError("burgers: بردار آغازین هم‌اندازهٔ nx "
                                "است")
            except EvalError:
                pass
            out = np.empty(nx)
            for i in range(nx):
                v = call(it, fun, [num(x[i])], "ic")
                try:
                    arr = np.asarray(H["as_array"](v), dtype=float)
                except Exception:
                    raise EvalError("burgers: ic باید اسکالر "
                                    "برگرداند") from None
                if arr.size != 1 or not np.isfinite(arr.ravel()[0]):
                    raise EvalError("burgers: ic باید اسکالر متناهی "
                                    "برگرداند")
                out[i] = arr.ravel()[0]
            return out

        u = initial(a[4])

        def godunov_flux(ul, ur):
            """Exact Godunov flux for f(u)=u^2/2 at interfaces."""
            fl = 0.5 * ul ** 2
            fr = 0.5 * ur ** 2
            shock = ul > ur
            speed = 0.5 * (ul + ur)
            flux_shock = np.where(speed >= 0, fl, fr)
            flux_rare = np.where(ul >= 0, fl,
                                 np.where(ur <= 0, fr, 0.0))
            return np.where(shock, flux_shock, flux_rare)

        def rhs(uu):
            if bc == "periodic":
                ul = uu
                ur = np.roll(uu, -1)
                flux = godunov_flux(ul, ur)
                dflux = (flux - np.roll(flux, 1)) / dx
                lap = (np.roll(uu, -1) - 2 * uu
                       + np.roll(uu, 1)) / dx ** 2
            else:
                ext = np.concatenate([[bc_vals[0]], uu,
                                      [bc_vals[1]]])
                flux = godunov_flux(ext[:-1], ext[1:])
                dflux = np.diff(flux) / dx
                lap = (ext[2:] - 2 * uu + ext[:-2]) / dx ** 2
            return -dflux + nu * lap

        snap_times = sorted(snapshots) if snapshots is not None \
            else []
        snap_out = []
        snap_idx = 0
        t = 0.0
        nsteps = 0
        mass0 = dx * np.sum(u)
        while t < tfinal - 1e-15:
            if nsteps > 5000000:
                raise EvalError("burgers: شمار گام از حد گذشت")
            umax = max(np.max(np.abs(u)), 1e-12)
            dt_adv = cfl * dx / umax
            dt_diff = cfl * dx ** 2 / (2 * nu) if nu > 0 \
                else math.inf
            dt = min(dt_adv, dt_diff, tfinal - t)
            if snap_idx < len(snap_times):
                dt = min(dt, max(snap_times[snap_idx] - t, 1e-15)) \
                    if snap_times[snap_idx] > t else dt
            # SSP-RK2 (Heun).
            u1 = u + dt * rhs(u)
            u = 0.5 * (u + u1 + dt * rhs(u1))
            t += dt
            nsteps += 1
            if not np.all(np.isfinite(u)):
                raise EvalError("burgers: جواب واگرا شد؛ CFL را "
                                "کوچک‌تر کن")
            while snap_idx < len(snap_times) \
                    and t >= snap_times[snap_idx] - 1e-12:
                snap_out.append(u.copy())
                snap_idx += 1
        fields = ["nsteps", "mass0", "massFinal", "maxU", "minU",
                  "snapshots", "bc"]
        info = StructArray(fields, [[{
            "nsteps": num(nsteps), "mass0": num(mass0),
            "massFinal": num(dx * np.sum(u)),
            "maxU": num(np.max(u)), "minU": num(np.min(u)),
            "snapshots": np.array(snap_out) if snap_out
            else np.empty((0, nx)),
            "bc": bc,
        }]])
        return multi_out(it, [x.reshape(1, -1),
                              np.array([[0.0, tfinal]]),
                              u.reshape(1, -1), info])

    return {"burgers": (
        burgers,
        "[x, t, U, info] = burgers(nu, xrange, nx, tfinal, @ic, "
        "'BC', 'periodic', 'Snapshots', ts)\n"
        "معادلهٔ برگرز گرانرو u_t + u*u_x = nu*u_xx با حجم محدود "
        "محافظه‌کار: شار Godunov دقیق برای بخش بی‌گرانرو (شوک با "
        "سرعت Rankine–Hugoniot و موج انبساطی درست)، پخش مرکزی، "
        "SSP-RK2 و زیرگام تطبیقی از حد CFL و پخش. BC تناوبی یا "
        "بردار دیریکلهٔ [uL uR] است و nu=0 مسئلهٔ شوک بی‌گرانرو "
        "است؛ x مرکز سلول‌ها و info جرم آغازین و نهایی است.\n"
        "مثال: [x, t, U, info] = burgers(0.01, [0 1], 400, 0.5, "
        "@(x) sin(2*pi*x))",
        (-1, 4), "حساب عددی")}
