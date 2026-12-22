"""Phase 608: quiverdata -- vector-field arrow data and diagnostics.

From grid vectors (x, y, U, V) builds arrow endpoints under a scale
(auto: longest arrow = 0.9 grid spacing, or explicit Scale, or unit
arrows with Normalize), plus per-arrow magnitude/angle and the
field's divergence and curl by central differences, speed
statistics and mean kinetic energy density.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "گرافیک و نمودار داده‌ای"
    OPTS = ["Scale", "Normalize"]

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"quiverdata: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"quiverdata: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"quiverdata: {what} ماتریس ناتهی است")
        return a

    def quiverdata(it, a):
        if len(a) < 4:
            raise EvalError("quiverdata: [arrows, info] = "
                            "quiverdata(x, y, U, V)")
        x = mat(a[0], "x").ravel()
        y = mat(a[1], "y").ravel()
        U = mat(a[2], "U")
        V = mat(a[3], "V")
        opts = H["name_value"]("quiverdata", list(a[4:]), OPTS)
        if U.shape != V.shape or U.shape != (y.size, x.size):
            raise EvalError("quiverdata: U و V باید numel(y) در numel(x) باشند")
        if min(U.shape) < 2 or max(U.shape) > 1000:
            raise EvalError("quiverdata: شبکه دست‌کم 2x2 و حداکثر 1000 است")
        if np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
            raise EvalError("quiverdata: x و y صعودی‌اند")
        if not (np.all(np.isfinite(U)) and np.all(np.isfinite(V))):
            raise EvalError("quiverdata: U و V باید سراسر متناهی باشند")

        mag = np.hypot(U, V)
        angle = (np.degrees(np.arctan2(V, U)) + 360) % 360
        dudx = np.gradient(U, x, axis=1)
        dudy = np.gradient(U, y, axis=0)
        dvdx = np.gradient(V, x, axis=1)
        dvdy = np.gradient(V, y, axis=0)
        divergence = dudx + dvdy
        curl = dvdx - dudy

        normalize = bool(H["scalar"](opts["Normalize"])) \
            if "Normalize" in opts else False
        if "Scale" in opts:
            scale = float(H["scalar"](opts["Scale"]))
            if scale <= 0:
                raise EvalError("quiverdata: Scale مثبت است")
        elif normalize:
            scale = 0.9 * min(np.diff(x).min(), np.diff(y).min())
        else:
            spacing = min(np.diff(x).min(), np.diff(y).min())
            scale = 0.9 * spacing / mag.max() if mag.max() > 0 else 1.0
        if normalize:
            du = np.where(mag > 0, U / np.where(mag == 0, 1, mag), 0) * scale
            dv = np.where(mag > 0, V / np.where(mag == 0, 1, mag), 0) * scale
        else:
            du, dv = U * scale, V * scale
        X, Y = np.meshgrid(x, y)
        arrows = np.column_stack([
            X.ravel(), Y.ravel(), U.ravel(), V.ravel(),
            (X + du).ravel(), (Y + dv).ravel(), mag.ravel(),
            angle.ravel(), divergence.ravel(), curl.ravel()])
        imax = np.unravel_index(int(np.argmax(mag)), mag.shape)
        num = lambda v: np.array([[float(v)]])
        fields = ["columns", "scale", "maxMagnitude", "maxAt",
                  "meanMagnitude", "rmsMagnitude", "meanDivergence",
                  "meanCurl", "maxAbsCurl", "meanKineticEnergy",
                  "stagnationCount", "n"]
        info = H["StructArray"](fields, [[{
            "columns": H["CellArray"]([[
                "x", "y", "u", "v", "x2", "y2", "magnitude",
                "angleDeg", "divergence", "curl"]]),
            "scale": num(scale),
            "maxMagnitude": num(mag.max()),
            "maxAt": np.array([[x[imax[1]], y[imax[0]]]]),
            "meanMagnitude": num(mag.mean()),
            "rmsMagnitude": num(np.sqrt(np.mean(mag ** 2))),
            "meanDivergence": num(divergence.mean()),
            "meanCurl": num(curl.mean()),
            "maxAbsCurl": num(np.abs(curl).max()),
            "meanKineticEnergy": num(0.5 * np.mean(mag ** 2)),
            "stagnationCount": num(np.sum(mag == 0)),
            "n": num(mag.size),
        }]])
        return H["multi_out"](it, [arrows, info])

    return {"quiverdata": (
        quiverdata,
        "[arrows, info] = quiverdata(x, y, U, V, 'Normalize', 1)\n"
        "دادهٔ میدان برداری: arrows برابر [x y u v x2 y2 magnitude "
        "angleDeg divergence curl] با سرِ پیکان مقیاس‌شده (خودکار: "
        "بلندترین پیکان ۰٫۹ فاصلهٔ شبکه؛ Normalize پیکان‌ها را واحد "
        "می‌کند) و info آمار سرعت، واگرایی و چرخش میانگین و انرژی "
        "جنبشی میانگین را دارد.\n"
        "مثال: [arrows, info] = quiverdata(-1:1, -1:1, "
        "[1 1 1; 0 0 0; -1 -1 -1], [-1 0 1; -1 0 1; -1 0 1])",
        (-1, 2), CAT)}
