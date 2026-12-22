"""Phase 384: wave1d -- 1-D wave equation, absorbing boundaries.

u_tt = c^2 u_xx + s(x,t) by the second-order leapfrog scheme with
a CFL check, Dirichlet / Neumann / Mur first-order absorbing
boundary conditions (the absorbing edge lets an outgoing pulse
leave with reflection coefficient O(dx^2) instead of bouncing),
initial displacement and velocity handles, and energy reporting
(kinetic + potential) so absorption is measurable.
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
            raise EvalError(f"wave1d: {what} باید بردار عددی باشد") \
                from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"wave1d: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel().astype(float)

    def scalar(v, what):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"wave1d: {what} باید اسکالر باشد") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"wave1d: {what} باید متناهی باشد")
        return x

    def call(it, fun, args, what):
        if isinstance(fun, str):
            return it.call_named(fun, args, 1)
        try:
            return it.call_handle(fun, args, 1)
        except AttributeError:
            raise EvalError(f"wave1d: {what} دستگیرهٔ تابع (@f) یا "
                            "نام تابع است") from None

    def wave1d(it, a):
        if len(a) < 7:
            raise EvalError("wave1d هفت ورودی می‌خواهد: [x, t, U, "
                            "info] = wave1d(c, [0 1], 201, 1, "
                            "0.001, @(x) sin(pi*x), @(x) 0)")
        c = scalar(a[0], "c")
        if c <= 0:
            raise EvalError("wave1d: سرعت موج c مثبت است")
        xr = vec(a[1], "xrange")
        if len(xr) != 2 or xr[1] <= xr[0]:
            raise EvalError("wave1d: بازه [xmin xmax] صعودی است")
        nx = scalar(a[2], "nx")
        if nx != int(nx) or not 3 <= nx <= 100000:
            raise EvalError("wave1d: nx عدد صحیح 3 تا 100000 است")
        nx = int(nx)
        tfinal = scalar(a[3], "tfinal")
        dt_req = scalar(a[4], "dt")
        if tfinal <= 0 or dt_req <= 0:
            raise EvalError("wave1d: tfinal و dt مثبت‌اند")
        opts = H["name_value"]("wave1d", a[7:],
                               ["BC", "Source", "Snapshots"])
        bc = "dirichlet"
        if "BC" in opts:
            text = H["text_of"](opts["BC"])
            if text is None or text.strip().lower() not in (
                    "dirichlet", "neumann", "mur", "absorbing"):
                raise EvalError("wave1d: BC یکی از 'dirichlet' و "
                                "'neumann' و 'mur' (جذب‌کننده) است")
            bc = text.strip().lower()
            if bc == "absorbing":
                bc = "mur"
        x = np.linspace(xr[0], xr[1], nx)
        dx = x[1] - x[0]
        nsteps = int(math.ceil(tfinal / dt_req - 1e-12))
        if nsteps > 2000000:
            raise EvalError("wave1d: شمار گام از حد گذشت")
        dt = tfinal / nsteps
        courant = c * dt / dx
        if courant > 1:
            raise EvalError(
                f"wave1d: شرط CFL نقض شد: c*dt/dx = {courant:.3g} "
                "باید حداکثر 1 باشد؛ dt را کوچک‌تر یا nx را کمتر کن")
        snapshots = None
        if "Snapshots" in opts:
            snapshots = vec(opts["Snapshots"], "Snapshots")
            if np.any(snapshots < 0) or np.any(snapshots > tfinal):
                raise EvalError("wave1d: Snapshots در [0, tfinal] است")
        source_fun = opts.get("Source")

        def field(fun, what, t=None):
            try:
                v = np.asarray(H["as_array"](fun), dtype=float)
                if v.size == nx:
                    return v.ravel().astype(float).copy()
                raise EvalError("wave1d: بردار آغازین هم‌اندازهٔ nx "
                                "است")
            except EvalError:
                pass
            out = np.empty(nx)
            for i in range(nx):
                args = [num(x[i])] if t is None else [num(x[i]),
                                                      num(t)]
                v = call(it, fun, args, what)
                try:
                    arr = np.asarray(H["as_array"](v), dtype=float)
                except Exception:
                    raise EvalError(f"wave1d: {what} باید اسکالر "
                                    "برگرداند") from None
                if arr.size != 1 or not np.isfinite(arr.ravel()[0]):
                    raise EvalError(f"wave1d: {what} باید اسکالر "
                                    "متناهی برگرداند")
                out[i] = arr.ravel()[0]
            return out

        u0 = field(a[5], "ic")
        v0 = field(a[6], "icvel")
        r2 = courant ** 2

        def apply_bc(uu, u_prev):
            if bc == "dirichlet":
                uu[0] = 0.0
                uu[-1] = 0.0
            elif bc == "neumann":
                uu[0] = uu[1]
                uu[-1] = uu[-2]
            else:  # Mur first-order absorbing
                coef = (courant - 1) / (courant + 1)
                uu[0] = u_prev[1] + coef * (uu[1] - u_prev[0])
                uu[-1] = u_prev[-2] + coef * (uu[-2] - u_prev[-1])
            return uu

        def laplacian(uu):
            lap = np.zeros(nx)
            lap[1:-1] = uu[:-2] - 2 * uu[1:-1] + uu[2:]
            return lap

        def energy(uu, uprev):
            vel = (uu - uprev) / dt
            grad = np.diff(uu) / dx
            return 0.5 * dx * (np.sum(vel ** 2)
                               + c ** 2 * np.sum(grad ** 2))

        u_prev = apply_bc(u0.copy(), u0)
        # First step with the initial velocity (Taylor).
        src0 = field(source_fun, "source", 0.0) \
            if source_fun is not None else 0.0
        u = u0 + dt * v0 + 0.5 * r2 * laplacian(u0) \
            + 0.5 * dt ** 2 * src0
        u = apply_bc(u, u_prev)
        snap_steps = {}
        if snapshots is not None:
            for s in snapshots:
                snap_steps[int(round(s / dt))] = s
        snap_out = []
        if 0 in snap_steps:
            snap_out.append(u_prev.copy())
        energies = [energy(u, u_prev)]
        for step in range(2, nsteps + 1):
            t = (step - 1) * dt
            src = field(source_fun, "source", t) \
                if source_fun is not None else 0.0
            u_next = 2 * u - u_prev + r2 * laplacian(u) \
                + dt ** 2 * src
            u_next = apply_bc(u_next, u)
            u_prev, u = u, u_next
            if step in snap_steps:
                snap_out.append(u.copy())
            if step == nsteps:
                energies.append(energy(u, u_prev))
        if nsteps == 1:
            energies.append(energy(u, u_prev))
        fields = ["nsteps", "courant", "energy0", "energyFinal",
                  "snapshots", "bc"]
        info = StructArray(fields, [[{
            "nsteps": num(nsteps), "courant": num(courant),
            "energy0": num(energies[0]),
            "energyFinal": num(energies[-1]),
            "snapshots": np.array(snap_out) if snap_out
            else np.empty((0, nx)),
            "bc": bc,
        }]])
        t_out = np.array([0.0, tfinal])
        return multi_out(it, [x.reshape(1, -1), t_out.reshape(1, -1),
                              u.reshape(1, -1), info])

    return {"wave1d": (
        wave1d,
        "[x, t, U, info] = wave1d(c, xrange, nx, tfinal, dt, @ic, "
        "@icvel, 'BC', 'mur', 'Snapshots', ts)\n"
        "معادلهٔ موج یک‌بعدی u_tt = c^2*u_xx با leapfrog مرتبهٔ ۲ و "
        "بررسی شرط CFL؛ شرط مرزی 'dirichlet' یا 'neumann' یا 'mur' "
        "جذب‌کننده است که پالس خروجی را با بازتاب ناچیز بیرون "
        "می‌فرستد. ic و icvel دستگیرهٔ @(x) یا بردارند، U میدان "
        "نهایی و info انرژی آغازین و نهایی و عکس‌های Snapshots "
        "است.\n"
        "مثال: [x, t, U, info] = wave1d(1, [0 1], 201, 0.5, "
        "0.002, @(x) sin(pi*x), @(x) 0)",
        (-1, 4), "حساب عددی")}
