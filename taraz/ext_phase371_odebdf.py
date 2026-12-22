"""Phase 371: odebdf -- stiff BDF with analytic Jacobian and mass.

ode15s already exists in the core; this is the stronger sibling:
variable-order BDF (scipy's vetted implementation) with an analytic
Jacobian handle, a constant mass matrix M (M y' = f(t,y), folded in
by one LU factorisation), event location with direction/terminal
flags, exact output times when tspan has more than two points, and
a stats struct (steps, function/Jacobian evaluations, LU count).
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
            raise EvalError(f"odebdf: {what} باید بردار عددی باشد") \
                from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"odebdf: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel().astype(float)

    def scalar(v, what):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"odebdf: {what} باید اسکالر باشد") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"odebdf: {what} باید متناهی باشد")
        return x

    def call(it, fun, args, what):
        if isinstance(fun, str):
            return it.call_named(fun, args, 1)
        try:
            return it.call_handle(fun, args, 1)
        except AttributeError:
            raise EvalError(f"odebdf: {what} دستگیرهٔ تابع (@f) یا "
                            "نام تابع است") from None

    def odebdf(it, a):
        if len(a) < 3:
            raise EvalError("odebdf دست‌کم سه ورودی می‌خواهد: "
                            "[t, y, info] = odebdf(@(t,y) -1000*y, "
                            "[0 1], 1)")
        fun = a[0]
        tspan = vec(a[1], "tspan")
        y0 = vec(a[2], "y0")
        if len(tspan) < 2 or tspan[0] == tspan[-1]:
            raise EvalError("odebdf: tspan دست‌کم دو نقطهٔ متفاوت "
                            "می‌خواهد")
        d = np.diff(tspan)
        if np.any(d == 0) or np.any(np.sign(d) != np.sign(d[0])):
            raise EvalError("odebdf: tspan باید یکنواخت باشد")
        opts = H["name_value"](
            "odebdf", a[3:],
            ["RelTol", "AbsTol", "Jacobian", "Mass", "MaxStep",
             "InitialStep", "Events"])
        rtol = scalar(opts["RelTol"], "RelTol") \
            if "RelTol" in opts else 1e-6
        atol = scalar(opts["AbsTol"], "AbsTol") \
            if "AbsTol" in opts else 1e-9
        if rtol <= 0 or atol < 0:
            raise EvalError("odebdf: RelTol مثبت و AbsTol نامنفی است")
        n = len(y0)
        nfev = [0]

        def rhs(t, y):
            nfev[0] += 1
            out = call(it, fun, [num(t), y.reshape(-1, 1)], "تابع")
            try:
                v = np.asarray(H["as_array"](out), dtype=float)
            except Exception:
                raise EvalError("odebdf: تابع باید بردار عددی "
                                "برگرداند") from None
            if v.size != n or not np.all(np.isfinite(v)):
                raise EvalError("odebdf: خروجی تابع باید هم‌اندازهٔ "
                                "y0 و متناهی باشد")
            return v.ravel()

        # Constant mass matrix: solve M y' = f as y' = M^{-1} f with
        # one factorisation; the Jacobian transforms the same way.
        minv = None
        if "Mass" in opts:
            try:
                mass = np.asarray(H["as_array"](opts["Mass"]),
                                  dtype=float)
            except Exception:
                raise EvalError("odebdf: Mass باید ماتریس عددی باشد") \
                    from None
            if mass.shape != (n, n) or not np.all(np.isfinite(mass)):
                raise EvalError("odebdf: Mass ماتریس مربعی هم‌اندازهٔ "
                                "y0 است")
            try:
                minv = np.linalg.inv(mass)
            except np.linalg.LinAlgError:
                raise EvalError("odebdf: Mass تکین است") from None

        def f(t, y):
            v = rhs(t, y)
            return v if minv is None else minv @ v

        jac = None
        if "Jacobian" in opts:
            jfun = opts["Jacobian"]

            def jac(t, y):
                out = call(it, jfun, [num(t), y.reshape(-1, 1)],
                           "Jacobian")
                try:
                    j = np.asarray(H["as_array"](out), dtype=float)
                except Exception:
                    raise EvalError("odebdf: Jacobian باید ماتریس "
                                    "عددی برگرداند") from None
                if j.shape != (n, n) or not np.all(np.isfinite(j)):
                    raise EvalError("odebdf: Jacobian ماتریس مربعی "
                                    "هم‌اندازهٔ y0 است")
                return j if minv is None else minv @ j

        events = None
        ev_meta = []
        if "Events" in opts:
            efun = opts["Events"]
            probe = call(it, efun, [num(tspan[0]), y0.reshape(-1, 1)],
                         "Events")
            try:
                pv = np.asarray(H["as_array"](probe), dtype=float)
            except Exception:
                raise EvalError("odebdf: Events باید ماتریس "
                                "[value isterminal direction] "
                                "برگرداند") from None
            if pv.ndim != 2 or pv.shape[1] != 3 or pv.shape[0] == 0:
                raise EvalError("odebdf: Events ماتریس "
                                "[value isterminal direction] با "
                                "یک سطر برای هر رویداد است")
            ev_meta = [(bool(pv[i, 1] != 0), int(np.sign(pv[i, 2])))
                       for i in range(pv.shape[0])]

            def make_event(i):
                def ev(t, y):
                    out = call(it, efun,
                               [num(t), y.reshape(-1, 1)], "Events")
                    m = np.asarray(H["as_array"](out), dtype=float)
                    return float(m[i, 0])
                ev.terminal = ev_meta[i][0]
                ev.direction = ev_meta[i][1]
                return ev
            events = [make_event(i) for i in range(len(ev_meta))]

        kw = {"method": "BDF", "rtol": rtol, "atol": atol}
        if jac is not None:
            kw["jac"] = jac
        if events is not None:
            kw["events"] = events
        if "MaxStep" in opts:
            ms = scalar(opts["MaxStep"], "MaxStep")
            if ms <= 0:
                raise EvalError("odebdf: MaxStep مثبت است")
            kw["max_step"] = ms
        if "InitialStep" in opts:
            h0 = scalar(opts["InitialStep"], "InitialStep")
            if h0 <= 0:
                raise EvalError("odebdf: InitialStep مثبت است")
            kw["first_step"] = h0
        if len(tspan) > 2:
            kw["t_eval"] = tspan
        from scipy.integrate import solve_ivp
        sol = solve_ivp(f, (tspan[0], tspan[-1]), y0, **kw)
        if not sol.success:
            raise EvalError("odebdf: انتگرال‌گیری ناتمام ماند: "
                            + str(sol.message))
        t_out = np.asarray(sol.t, dtype=float).reshape(-1, 1)
        y_out = np.asarray(sol.y, dtype=float).T
        te = np.empty((0, 1))
        ye = np.empty((0, n))
        ie = np.empty((0, 1))
        if events is not None and sol.t_events is not None:
            rows_t, rows_y, rows_i = [], [], []
            for i, (tt, yy) in enumerate(
                    zip(sol.t_events, sol.y_events)):
                for k in range(len(tt)):
                    rows_t.append(tt[k])
                    rows_y.append(yy[k])
                    rows_i.append(i + 1)
            if rows_t:
                order = np.argsort(rows_t, kind="stable") \
                    if tspan[-1] > tspan[0] else \
                    np.argsort([-v for v in rows_t], kind="stable")
                te = np.array([[rows_t[k]] for k in order])
                ye = np.array([rows_y[k] for k in order])
                ie = np.array([[rows_i[k]] for k in order],
                              dtype=float)
        fields = ["nsteps", "nfev", "njev", "nlu", "te", "ye", "ie",
                  "solver"]
        info = StructArray(fields, [[{
            "nsteps": num(max(len(sol.t) - 1, 0)),
            "nfev": num(nfev[0]),
            "njev": num(getattr(sol, "njev", 0)),
            "nlu": num(getattr(sol, "nlu", 0)),
            "te": te, "ye": ye, "ie": ie,
            "solver": "BDF",
        }]])
        return multi_out(it, [t_out, y_out, info])

    return {"odebdf": (
        odebdf,
        "[t, y, info] = odebdf(@f, tspan, y0, 'Jacobian', @jac, "
        "'Mass', M, 'RelTol', 1e-8)\n"
        "حل‌گر سخت BDF با مرتبهٔ متغیر (گونهٔ قوی‌تر ode15s): "
        "ژاکوبین تحلیلی با دستگیرهٔ @(t,y)، ماتریس جرم ثابت در "
        "M*y' = f(t,y)، رویداد با Events به صورت ماتریس "
        "[value isterminal direction] و آمار گام و ارزیابی در info "
        "با te و ye و ie. tspan با بیش از دو نقطه دقیقاً همان "
        "زمان‌ها را می‌دهد و جهت وارونه هم رواست.\n"
        "مثال: [t, y, info] = odebdf(@(t, y) -1000*y, [0 1], 1, "
        "'Jacobian', @(t, y) -1000)",
        (-1, 3), "حساب عددی")}
