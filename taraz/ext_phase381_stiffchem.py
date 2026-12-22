"""Phase 381: stiffchem -- stiff chemical kinetics.

Mass-action kinetics from a stoichiometry matrix: with species
rows and reaction columns, rate_j = k_j * prod_i y_i^order_ij
(orders default to the reactant stoichiometries, i.e. the negative
entries of S, and can be overridden with 'Orders' for catalytic
steps), dy/dt = S * rate, integrated by BDF with the exact
analytic Jacobian S * d(rate)/dy.  Presets 'robertson' and
'vanderpol' cover the two canonical stiff test problems.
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
            raise EvalError(f"stiffchem: {what} باید بردار عددی "
                            "باشد") from None
        if a.ndim != 2 or min(a.shape) != 1 or a.size == 0 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"stiffchem: {what} بردار عددی ناتهی و "
                            "متناهی است")
        return a.ravel().astype(float)

    def mat(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"stiffchem: {what} باید ماتریس عددی "
                            "باشد") from None
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"stiffchem: {what} ماتریس عددی ناتهی و "
                            "متناهی است")
        return a.astype(float)

    def scalar(v, what):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"stiffchem: {what} باید اسکالر باشد") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"stiffchem: {what} باید متناهی باشد")
        return x

    def stiffchem(it, a):
        if len(a) < 2:
            raise EvalError("stiffchem دست‌کم دو ورودی می‌خواهد: "
                            "[t, y, info] = stiffchem(S, k, tspan, "
                            "y0) یا stiffchem('robertson', [0 40])")
        preset = H["text_of"](a[0])
        opts_start = None
        if preset is not None:
            name = preset.strip().lower()
            if name == "robertson":
                # A->B (0.04); B+C->A+C (1e4); 2B->B+C (3e7).
                stoich = np.array([[-1, 1, 0],
                                   [1, -1, -1],
                                   [0, 0, 1]], dtype=float)
                orders = np.array([[1, 0, 0],
                                   [0, 1, 2],
                                   [0, 1, 0]], dtype=float)
                rates_k = np.array([0.04, 1e4, 3e7])
                y0 = np.array([1.0, 0.0, 0.0])
                tspan = vec(a[1], "tspan")
                opts_start = 2
                preset_orders = orders
            elif name == "vanderpol":
                tspan = vec(a[1], "tspan")
                opts_start = 2
                stoich = None
            else:
                raise EvalError("stiffchem: پیش‌فرض یکی از "
                                "'robertson' و 'vanderpol' است")
        else:
            stoich = mat(a[0], "S")
            if len(a) < 4:
                raise EvalError("stiffchem چهار ورودی می‌خواهد: "
                                "[t, y, info] = stiffchem(S, k, "
                                "tspan, y0)")
            rates_k = vec(a[1], "k")
            tspan = vec(a[2], "tspan")
            y0 = vec(a[3], "y0")
            opts_start = 4
            preset_orders = None
        if len(tspan) < 2 or tspan[0] == tspan[-1] \
                or np.any(np.diff(tspan) == 0):
            raise EvalError("stiffchem: tspan دست‌کم دو نقطهٔ متفاوت"
                            " می‌خواهد")
        opts = H["name_value"]("stiffchem", a[opts_start:],
                               ["RelTol", "AbsTol", "Orders", "Mu"])
        rtol = scalar(opts["RelTol"], "RelTol") \
            if "RelTol" in opts else 1e-9
        atol = scalar(opts["AbsTol"], "AbsTol") \
            if "AbsTol" in opts else 1e-12
        if rtol <= 0 or atol < 0:
            raise EvalError("stiffchem: RelTol مثبت و AbsTol نامنفی "
                            "است")
        from scipy.integrate import solve_ivp
        if preset is not None and preset.strip().lower() == \
                "vanderpol":
            mu = scalar(opts["Mu"], "Mu") if "Mu" in opts else 1000.0
            if mu <= 0:
                raise EvalError("stiffchem: Mu مثبت است")

            def f(t, y):
                return np.array([y[1],
                                 mu * (1 - y[0] ** 2) * y[1] - y[0]])

            def jac(t, y):
                return np.array([[0, 1],
                                 [-2 * mu * y[0] * y[1] - 1,
                                  mu * (1 - y[0] ** 2)]])
            y0 = np.array([2.0, 0.0])
            kw = {"method": "BDF", "jac": jac}
            rates_final = np.empty((1, 0))
        else:
            nsp, nrx = stoich.shape
            if len(rates_k) != nrx:
                raise EvalError("stiffchem: k هم‌اندازهٔ شمار "
                                "واکنش‌ها (ستون‌های S) است")
            if len(y0) != nsp:
                raise EvalError("stiffchem: y0 هم‌اندازهٔ شمار "
                                "گونه‌ها (سطرهای S) است")
            if np.any(rates_k < 0):
                raise EvalError("stiffchem: ثابت‌های نرخ نامنفی‌اند")
            if "Orders" in opts:
                orders = mat(opts["Orders"], "Orders")
                if orders.shape != stoich.shape:
                    raise EvalError("stiffchem: Orders هم‌اندازهٔ S "
                                    "است")
            elif preset_orders is not None:
                orders = preset_orders
            else:
                orders = np.maximum(-stoich, 0.0)
            if np.any(orders < 0):
                raise EvalError("stiffchem: مرتبه‌های واکنش نامنفی‌اند")

            def reaction_rates(y):
                yc = np.maximum(y, 0.0)
                # Direct product (orders are small integers in
                # practice); zero concentration with positive order
                # gives zero rate exactly.
                rate = rates_k.copy()
                for jidx in range(nrx):
                    for i in range(nsp):
                        if orders[i, jidx] > 0:
                            rate[jidx] *= yc[i] ** orders[i, jidx]
                return rate

            def f(t, y):
                return stoich @ reaction_rates(y)

            def jac(t, y):
                yc = np.maximum(y, 0.0)
                rate = reaction_rates(y)
                drate = np.zeros((nrx, nsp))
                for jidx in range(nrx):
                    for i in range(nsp):
                        o = orders[i, jidx]
                        if o == 0:
                            continue
                        if yc[i] > 0:
                            drate[jidx, i] = rate[jidx] * o / yc[i]
                        elif o == 1:
                            prod = rates_k[jidx]
                            for q in range(nsp):
                                if q != i and orders[q, jidx] > 0:
                                    prod *= yc[q] ** orders[q, jidx]
                            drate[jidx, i] = prod
                return stoich @ drate
            kw = {"method": "BDF", "jac": jac}
            rates_final = None
        if len(tspan) > 2:
            kw["t_eval"] = tspan
        sol = solve_ivp(f, (tspan[0], tspan[-1]), y0, rtol=rtol,
                        atol=atol, **kw)
        if not sol.success:
            raise EvalError("stiffchem: انتگرال‌گیری ناتمام ماند: "
                            + str(sol.message))
        t_out = np.asarray(sol.t, dtype=float)
        y_out = np.asarray(sol.y, dtype=float).T
        if rates_final is None:
            rates_final = reaction_rates(y_out[-1]).reshape(1, -1)
        fields = ["nsteps", "nfev", "njev", "finalRates", "solver"]
        info = StructArray(fields, [[{
            "nsteps": num(max(len(t_out) - 1, 0)),
            "nfev": num(sol.nfev), "njev": num(sol.njev),
            "finalRates": rates_final, "solver": "BDF",
        }]])
        return multi_out(it, [t_out.reshape(-1, 1), y_out, info])

    return {"stiffchem": (
        stiffchem,
        "[t, y, info] = stiffchem(S, k, tspan, y0, 'Orders', O)  "
        "یا  [t, y] = stiffchem('robertson', [0 40])\n"
        "سینتیک شیمیایی سخت با قانون جرم: S ماتریس استوکیومتری "
        "(گونه در واکنش)، نرخ هر واکنش k_j*prod(y_i^order_ij) با "
        "مرتبهٔ پیش‌فرض از واکنش‌دهنده‌های S و 'Orders' برای گام "
        "کاتالیستی؛ BDF با ژاکوبین تحلیلی دقیق. پیش‌فرض‌های "
        "'robertson' و 'vanderpol' (با 'Mu') هم هست و "
        "info.finalRates نرخ واکنش‌ها در پایان است.\n"
        "مثال: [t, y, info] = stiffchem([-1 0; 1 -1; 0 1], "
        "[1 100], [0 1], [1; 0; 0])",
        (-1, 3), "حساب عددی")}
