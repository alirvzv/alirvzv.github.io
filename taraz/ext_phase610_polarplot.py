"""Phase 610: polarplot -- polar-curve geometry and axis data.

Converts (theta, r) to Cartesian, unwraps theta, and computes arc
length, the polar sector area 0.5*int(r^2 dtheta), polygon area and
centroid when the curve closes, radial nice ticks, angular ticks,
bounds and the closure gap.  Theta is radians unless 'Degrees', 1.
Negative r is honoured (point flips through the origin), as in
MATLAB polarplot.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "گرافیک و نمودار داده‌ای"
    OPTS = ["Degrees"]

    def vec(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"polarplot: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"polarplot: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or min(a.shape) != 1:
            raise EvalError(f"polarplot: {what} بردار ناتهی است")
        return a.ravel()

    def polarplot(it, a):
        if len(a) < 2:
            raise EvalError("polarplot: [data, info] = polarplot(theta, r)")
        theta = vec(a[0], "theta")
        r = vec(a[1], "r")
        if theta.size != r.size or theta.size < 2:
            raise EvalError("polarplot: theta و r هم‌طول و دست‌کم 2 عضوی‌اند")
        if theta.size > 200000:
            raise EvalError("polarplot: حداکثر 200000 نقطه")
        opts = H["name_value"]("polarplot", list(a[2:]), OPTS)
        degrees = bool(H["scalar"](opts["Degrees"])) \
            if "Degrees" in opts else False
        if not (np.all(np.isfinite(theta)) and np.all(np.isfinite(r))):
            raise EvalError("polarplot: theta و r باید متناهی باشند")
        th = np.radians(theta) if degrees else theta.copy()
        unwrapped = np.unwrap(th)
        x = r * np.cos(th)
        y = r * np.sin(th)
        seg_len = np.hypot(np.diff(x), np.diff(y))
        cum_arc = np.concatenate([[0.0], np.cumsum(seg_len)])
        sector_area = 0.5 * float(np.trapz(r ** 2, unwrapped))
        gap = float(np.hypot(x[-1] - x[0], y[-1] - y[0]))
        closed = gap <= 1e-9 * max(1.0, np.abs(r).max())
        # Polygon area/centroid over the (possibly open) vertex ring.
        xr = np.concatenate([x, x[:1]])
        yr = np.concatenate([y, y[:1]])
        cross = xr[:-1] * yr[1:] - xr[1:] * yr[:-1]
        poly_area = 0.5 * float(cross.sum())
        if abs(poly_area) > 1e-14:
            cx = float(np.sum((xr[:-1] + xr[1:]) * cross)
                       / (6 * poly_area))
            cy = float(np.sum((yr[:-1] + yr[1:]) * cross)
                       / (6 * poly_area))
        else:
            cx, cy = float(x.mean()), float(y.mean())
        rmax = float(np.abs(r).max())
        raw = rmax / 4 if rmax > 0 else 0.25
        mag = 10.0 ** np.floor(np.log10(raw)) if raw > 0 else 1.0
        step = min((1, 2, 2.5, 5, 10),
                   key=lambda c: abs(c * mag - raw)) * mag
        r_ticks = np.arange(0, rmax + 0.5 * step, step)
        data = np.column_stack([theta, r, x, y, cum_arc,
                                np.degrees(unwrapped)])
        num = lambda v: np.array([[float(v)]])
        fields = ["columns", "arcLength", "sectorArea", "polygonArea",
                  "centroid", "closureGap", "isClosed", "rMax",
                  "rTicks", "thetaTicksDeg", "xLim", "yLim",
                  "thetaSpanDeg", "meanR"]
        info = H["StructArray"](fields, [[{
            "columns": H["CellArray"]([[
                "theta", "r", "x", "y", "cumArc", "thetaUnwrappedDeg"]]),
            "arcLength": num(cum_arc[-1]),
            "sectorArea": num(sector_area),
            "polygonArea": num(poly_area),
            "centroid": np.array([[cx, cy]]),
            "closureGap": num(gap),
            "isClosed": H["logical_scalar"](closed),
            "rMax": num(rmax),
            "rTicks": r_ticks.reshape(1, -1),
            "thetaTicksDeg": np.arange(0, 360, 30).reshape(1, -1)
            .astype(float),
            "xLim": np.array([[x.min(), x.max()]]),
            "yLim": np.array([[y.min(), y.max()]]),
            "thetaSpanDeg": num(np.degrees(unwrapped[-1] - unwrapped[0])),
            "meanR": num(r.mean()),
        }]])
        return H["multi_out"](it, [data, info])

    return {"polarplot": (
        polarplot,
        "[data, info] = polarplot(theta, r, 'Degrees', 1)\n"
        "هندسهٔ منحنی قطبی: data برابر [theta r x y cumArc "
        "thetaUnwrappedDeg] و info طول کمان، مساحت قطاعی "
        "۰٫۵∫r²dθ، مساحت و مرکز ثقل چندضلعی، شکاف بستار، تیک‌های "
        "شعاعی خوش‌عدد و تیک‌های زاویه‌ای ۳۰ درجه‌ای را دارد. theta "
        "رادیان است مگر Degrees=1؛ r منفی از مبدأ عبور می‌کند.\n"
        "مثال: [data, info] = polarplot(linspace(0, 2*pi, 129), ones(1, 129))",
        (-1, 2), CAT)}
