"""Phase 816: Lighthill-Whitham-Richards traffic flow by the
Godunov (cell-transmission) scheme with a Greenshields fundamental
diagram v(rho) = vf*(1-rho/rhojam), q(rho) = rho*v(rho).  The flux
across a cell interface is min(demand of the upstream cell, supply
of the downstream cell); ghost cells copy the edge density
(zero-gradient boundary).  CFL condition vf*dt/dx <= 1 is enforced.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def vec(name, v):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(f"lwrflow: {name} باید عددی باشد") \
                from None
        if a.size == 0 or min(a.shape) != 1:
            raise EvalError(f"lwrflow: {name} بردار ناتهی است")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"lwrflow: {name} مقدار نامتناهی دارد")
        return a.ravel()

    def pos_scalar(name, v):
        try:
            x = float(H["scalar"](v))
        except (EvalError, TypeError, ValueError):
            raise EvalError(f"lwrflow: {name} عدد است") from None
        if not np.isfinite(x) or x <= 0:
            raise EvalError(f"lwrflow: {name} عدد مثبت است")
        return x

    def lwrflow(it, a):
        if len(a) != 6:
            raise EvalError(
                "lwrflow شش ورودی می‌خواهد: "
                "[rho, info] = lwrflow(rho0, vf, rhojam, dx, dt, "
                "steps)")
        rho = vec("rho0", a[0]).copy()
        vf = pos_scalar("vf", a[1])
        rhojam = pos_scalar("rhojam", a[2])
        dx = pos_scalar("dx", a[3])
        dt = pos_scalar("dt", a[4])
        steps_f = pos_scalar("steps", a[5])
        if steps_f != int(steps_f) or steps_f > 100000:
            raise EvalError(
                "lwrflow: steps عدد صحیح مثبت تا ۱۰۰۰۰۰ است")
        steps = int(steps_f)
        if np.any(rho < 0) or np.any(rho > rhojam):
            raise EvalError(
                "lwrflow: چگالی هر سلول میان ۰ و rhojam است")
        cfl = vf * dt / dx
        if cfl > 1.0 + 1e-12:
            raise EvalError(
                "lwrflow: شرط CFL نقض شده است؛ vf*dt/dx باید "
                "حداکثر ۱ باشد، dt را کوچک‌تر یا dx را بزرگ‌تر "
                "بگیر")
        rhoc = 0.5 * rhojam
        qmax = 0.25 * vf * rhojam

        def flow(r):
            return r * vf * (1.0 - r / rhojam)

        def demand(r):
            return np.where(r <= rhoc, flow(r), qmax)

        def supply(r):
            return np.where(r <= rhoc, qmax, flow(r))

        n = rho.size
        hist = np.empty((steps + 1, n))
        hist[0] = rho
        for k in range(steps):
            ext = np.empty(n + 2)
            ext[1:-1] = rho
            ext[0] = rho[0]
            ext[-1] = rho[-1]
            flux = np.minimum(demand(ext[:-1]), supply(ext[1:]))
            rho = rho - (dt / dx) * (flux[1:] - flux[:-1])
            rho = np.clip(rho, 0.0, rhojam)
            hist[k + 1] = rho
        speed = vf * (1.0 - rho / rhojam)
        fields = ["history", "flow", "speed", "capacity",
                  "criticalDensity", "cfl", "vehicles"]
        row = {
            "history": hist,
            "flow": np.array([flow(rho)]),
            "speed": np.array([speed]),
            "capacity": np.array([[qmax]]),
            "criticalDensity": np.array([[rhoc]]),
            "cfl": np.array([[cfl]]),
            "vehicles": np.array([[float(np.sum(rho) * dx)]]),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [np.array([rho]), info])

    help_text = (
        "[rho, info] = lwrflow(rho0, vf, rhojam, dx, dt, steps)\n"
        "جریان ترافیک لایت‌هیل–ویتم–ریچاردز با طرح گودونوف "
        "(انتقال سلولی) و نمودار بنیادی گرین‌شیلدز "
        "v=vf*(1-rho/rhojam): rho0 چگالی آغازین هر سلول، vf سرعت "
        "آزاد، rhojam چگالی انسداد، dx طول سلول، dt گام زمانی و "
        "steps شمار گام‌هاست؛ واحدها باید سازگار باشند (مثلاً "
        "خودرو بر کیلومتر، کیلومتر بر ساعت، کیلومتر و ساعت). "
        "شار هر مرز min(تقاضای سلول بالادست، عرضهٔ سلول "
        "پایین‌دست) است و سلول‌های مرزی گرادیان صفر دارند. شرط "
        "CFL یعنی vf*dt/dx<=1 واجب است و نقض آن خطاست. rho "
        "چگالی پایانی و info تاریخچهٔ چگالی (سطر هر گام)، جریان "
        "و سرعت پایانی هر سلول، ظرفیت qmax=vf*rhojam/4، چگالی "
        "بحرانی rhojam/2 و شمار خودروهای جاده را می‌دهد.\n"
        "مثال: [rho, info] = lwrflow([20 20 20 20], 60, 120, "
        "0.5, 0.005, 10)")
    return {"lwrflow": (lwrflow, help_text, (6, 2),
                        "جعبه‌ابزار مهندسی صنایع")}
