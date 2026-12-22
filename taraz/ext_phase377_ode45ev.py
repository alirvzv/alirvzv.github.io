"""Phase 377: ode45ev -- high-order RK with events + dense output.

ode45 already exists; this sibling integrates with Dormand-Prince
8(5,3) (far fewer steps at tight tolerance), locates any number of
events with direction filtering and terminal flags on the dense
output, and returns either a deval-compatible sol struct (x, y, yp,
xe, ye, ie) or [t, y, te, ye, ie, info].  Dense evaluation at
arbitrary points is available through the 'Dense' option, whose
values land in info.denseY -- no re-integration.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, what, empty_ok=False):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            if empty_ok:
                return np.empty(0)
            raise EvalError(f"ode45ev: {what} باید بردار عددی باشد") \
                from None
        if a.size == 0 and empty_ok:
            return np.empty(0)
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"ode45ev: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel().astype(float)

    def scalar(v, what):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"ode45ev: {what} باید اسکالر باشد") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"ode45ev: {what} باید متناهی باشد")
        return x

    def call(it, fun, args, what):
        if isinstance(fun, str):
            return it.call_named(fun, args, 1)
        try:
            return it.call_handle(fun, args, 1)
        except AttributeError:
            raise EvalError(f"ode45ev: {what} دستگیرهٔ تابع (@f) یا "
                            "نام تابع است") from None

    def ode45ev(it, a):
        if len(a) < 3:
            raise EvalError("ode45ev دست‌کم سه ورودی می‌خواهد: "
                            "[t, y, te, ye, ie] = ode45ev(@(t,y) "
                            "-y, [0 5], 1, @(t,y) [y-0.5, 1, -1])")
        fun = a[0]
        tspan = vec(a[1], "tspan")
        y0 = vec(a[2], "y0")
        if len(tspan) < 2 or tspan[0] == tspan[-1]:
            raise EvalError("ode45ev: tspan دست‌کم دو نقطهٔ متفاوت "
                            "می‌خواهد")
        d = np.diff(tspan)
        if np.any(d == 0) or np.any(np.sign(d) != np.sign(d[0])):
            raise EvalError("ode45ev: tspan باید یکنواخت باشد")
        rest = list(a[3:])
        ev_fun = None
        if rest and not isinstance(rest[0], str):
            candidate = rest.pop(0)
            if not (isinstance(candidate, np.ndarray)
                    and candidate.size == 0):
                ev_fun = candidate
        opts = H["name_value"](
            "ode45ev", rest,
            ["RelTol", "AbsTol", "MaxStep", "Dense"])
        rtol = scalar(opts["RelTol"], "RelTol") \
            if "RelTol" in opts else 1e-9
        atol = scalar(opts["AbsTol"], "AbsTol") \
            if "AbsTol" in opts else 1e-12
        if rtol <= 0 or atol < 0:
            raise EvalError("ode45ev: RelTol مثبت و AbsTol نامنفی "
                            "است")
        n = len(y0)
        nfev = [0]

        def rhs(t, y):
            nfev[0] += 1
            out = call(it, fun, [num(t), y.reshape(-1, 1)], "تابع")
            try:
                v = np.asarray(H["as_array"](out), dtype=float)
            except Exception:
                raise EvalError("ode45ev: تابع باید بردار عددی "
                                "برگرداند") from None
            if v.size != n or not np.all(np.isfinite(v)):
                raise EvalError("ode45ev: خروجی تابع باید هم‌اندازهٔ "
                                "y0 و متناهی باشد")
            return v.ravel()

        events = None
        if ev_fun is not None:
            probe = call(it, ev_fun,
                         [num(tspan[0]), y0.reshape(-1, 1)], "رویداد")
            try:
                pv = np.asarray(H["as_array"](probe), dtype=float)
            except Exception:
                raise EvalError("ode45ev: تابع رویداد باید ماتریس "
                                "[value isterminal direction] "
                                "برگرداند") from None
            if pv.ndim != 2 or pv.shape[1] != 3 or pv.shape[0] == 0 \
                    or not np.all(np.isfinite(pv)):
                raise EvalError("ode45ev: تابع رویداد ماتریس "
                                "[value isterminal direction] با "
                                "یک سطر برای هر رویداد است")

            def make_event(i):
                def ev(t, y):
                    out = call(it, ev_fun,
                               [num(t), y.reshape(-1, 1)], "رویداد")
                    m = np.asarray(H["as_array"](out), dtype=float)
                    return float(m[i, 0])
                ev.terminal = bool(pv[i, 1] != 0)
                ev.direction = int(np.sign(pv[i, 2]))
                return ev
            events = [make_event(i) for i in range(pv.shape[0])]

        kw = {"method": "DOP853", "rtol": rtol, "atol": atol,
              "dense_output": True}
        if events is not None:
            kw["events"] = events
        if "MaxStep" in opts:
            ms = scalar(opts["MaxStep"], "MaxStep")
            if ms <= 0:
                raise EvalError("ode45ev: MaxStep مثبت است")
            kw["max_step"] = ms
        if len(tspan) > 2:
            kw["t_eval"] = tspan
        from scipy.integrate import solve_ivp
        sol = solve_ivp(rhs, (tspan[0], tspan[-1]), y0, **kw)
        if not sol.success:
            raise EvalError("ode45ev: انتگرال‌گیری ناتمام ماند: "
                            + str(sol.message))
        t_out = np.asarray(sol.t, dtype=float)
        y_out = np.asarray(sol.y, dtype=float).T
        te_rows, ye_rows, ie_rows = [], [], []
        if events is not None and sol.t_events is not None:
            for i, (tt, yy) in enumerate(
                    zip(sol.t_events, sol.y_events)):
                for k in range(len(tt)):
                    te_rows.append(tt[k])
                    ye_rows.append(yy[k])
                    ie_rows.append(i + 1)
        if te_rows:
            order = np.argsort(te_rows, kind="stable") \
                if tspan[-1] > tspan[0] else \
                np.argsort([-v for v in te_rows], kind="stable")
            te = np.array([[te_rows[k]] for k in order])
            ye = np.array([ye_rows[k] for k in order])
            ie = np.array([[ie_rows[k]] for k in order], dtype=float)
        else:
            te = np.empty((0, 1))
            ye = np.empty((0, n))
            ie = np.empty((0, 1))
        dense_t = np.empty((0, 1))
        dense_y = np.empty((0, n))
        if "Dense" in opts:
            dq = vec(opts["Dense"], "Dense")
            lo = min(tspan[0], t_out[-1])
            hi = max(tspan[0], t_out[-1])
            if np.any(dq < lo) or np.any(dq > hi):
                raise EvalError("ode45ev: نقطه‌های Dense باید درون "
                                "بازهٔ انتگرال‌گیری باشند")
            dense_t = dq.reshape(-1, 1)
            dense_y = np.asarray(sol.sol(dq), dtype=float).T
        yp = np.array([rhs(t_out[i], y_out[i])
                       for i in range(len(t_out))])
        requested = it._nout_stack[-1] \
            if getattr(it, "_nout_stack", None) else 1
        if requested <= 1:
            fields = ["x", "y", "yp", "xe", "ye", "ie", "solver"]
            struct = StructArray(fields, [[{
                "x": t_out.reshape(1, -1), "y": y_out.T,
                "yp": yp.T, "xe": te.T, "ye": ye.T, "ie": ie.T,
                "solver": "DOP853",
            }]])
            return struct
        fields = ["nsteps", "nfev", "denseT", "denseY", "solver"]
        info = StructArray(fields, [[{
            "nsteps": num(max(len(t_out) - 1, 0)),
            "nfev": num(nfev[0]), "denseT": dense_t,
            "denseY": dense_y, "solver": "DOP853",
        }]])
        return multi_out(it, [t_out.reshape(-1, 1), y_out, te, ye,
                              ie, info])

    return {"ode45ev": (
        ode45ev,
        "[t, y, te, ye, ie, info] = ode45ev(@f, tspan, y0, "
        "@events, 'Dense', tq, 'RelTol', 1e-10)  یا  sol = "
        "ode45ev(@f, tspan, y0, @events)\n"
        "رونگه–کوتای Dormand–Prince مرتبهٔ ۸ با رویداد و خروجی "
        "متراکم (گونهٔ قوی‌تر ode45): چند رویداد هم‌زمان با جهت و "
        "پایانی‌بودن از ماتریس [value isterminal direction]، مکان "
        "رویداد از خروجی متراکم، ارزیابی متراکم در نقطه‌های Dense "
        "در info.denseY و ساختار sol سازگار با deval در تک‌خروجی. "
        "رویداد نخواستن یعنی [] به جای دستگیره.\n"
        "مثال: [t, y, te, ye, ie] = ode45ev(@(t, y) -y, [0 5], 1, "
        "@(t, y) [y(1) - 0.5, 1, -1])",
        (-1, 6), "حساب عددی")}
