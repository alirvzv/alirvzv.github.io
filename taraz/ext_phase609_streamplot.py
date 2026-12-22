"""Phase 609: streamplot -- streamlines of a 2-D vector field.

Integrates streamlines from seed points (explicit matrix or a
SeedGrid) with RK4 on bilinearly interpolated (U, V), forward,
backward or both ways.  Integration stops at the domain boundary,
at stagnation points, or after MaxSteps; each line's length,
endpoint and stop reason are reported.  Step is in data units and
the direction is normalised, so lines are arc-length parametrised.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "گرافیک و نمودار داده‌ای"
    OPTS = ["Seeds", "SeedGrid", "Step", "MaxSteps", "Direction"]

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"streamplot: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"streamplot: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"streamplot: {what} ماتریس ناتهی است")
        return a

    def streamplot(it, a):
        if len(a) < 4:
            raise EvalError("streamplot: [lines, info] = "
                            "streamplot(x, y, U, V, 'Seeds', [x0 y0])")
        x = mat(a[0], "x").ravel()
        y = mat(a[1], "y").ravel()
        U = mat(a[2], "U")
        V = mat(a[3], "V")
        opts = H["name_value"]("streamplot", list(a[4:]), OPTS)
        if U.shape != V.shape or U.shape != (y.size, x.size):
            raise EvalError("streamplot: U و V باید numel(y) در numel(x) باشند")
        if min(U.shape) < 2 or max(U.shape) > 1000:
            raise EvalError("streamplot: شبکه دست‌کم 2x2 و حداکثر 1000 است")
        if np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
            raise EvalError("streamplot: x و y صعودی‌اند")
        if not (np.all(np.isfinite(U)) and np.all(np.isfinite(V))):
            raise EvalError("streamplot: U و V باید سراسر متناهی باشند")
        direction = H["text_of"](opts["Direction"]).strip().lower() \
            if "Direction" in opts and H["text_of"](opts["Direction"]) \
            else "forward"
        if direction not in ("forward", "backward", "both"):
            raise EvalError("streamplot: Direction یکی از 'forward' و "
                            "'backward' و 'both' است")
        span = min(x[-1] - x[0], y[-1] - y[0])
        step = float(H["scalar"](opts["Step"])) if "Step" in opts \
            else span / 200.0
        if step <= 0:
            raise EvalError("streamplot: Step مثبت است")
        max_steps = int(H["scalar"](opts["MaxSteps"])) \
            if "MaxSteps" in opts else 2000
        if max_steps < 1 or max_steps > 100000:
            raise EvalError("streamplot: MaxSteps میان 1 و 100000 است")

        if "Seeds" in opts:
            seeds = mat(opts["Seeds"], "Seeds")
            if seeds.shape[1] != 2:
                raise EvalError("streamplot: Seeds ماتریس n در 2 است")
        else:
            sg = mat(opts["SeedGrid"], "SeedGrid").ravel() \
                if "SeedGrid" in opts else np.array([5.0, 5.0])
            if sg.size != 2 or np.any(sg < 1) or np.any(sg > 100):
                raise EvalError("streamplot: SeedGrid برابر [nx ny] تا 100 است")
            sx = np.linspace(x[0], x[-1], int(sg[0]) + 2)[1:-1] \
                if sg[0] > 1 else np.array([0.5 * (x[0] + x[-1])])
            sy = np.linspace(y[0], y[-1], int(sg[1]) + 2)[1:-1] \
                if sg[1] > 1 else np.array([0.5 * (y[0] + y[-1])])
            seeds = np.array([[px, py] for py in sy for px in sx])
        if seeds.shape[0] > 1000:
            raise EvalError("streamplot: حداکثر 1000 بذر")

        def field(px, py):
            if px < x[0] or px > x[-1] or py < y[0] or py > y[-1]:
                return None
            i = min(max(np.searchsorted(x, px) - 1, 0), x.size - 2)
            j = min(max(np.searchsorted(y, py) - 1, 0), y.size - 2)
            tx = (px - x[i]) / (x[i + 1] - x[i])
            ty = (py - y[j]) / (y[j + 1] - y[j])
            def interp(F):
                return ((F[j, i] * (1 - tx) + F[j, i + 1] * tx) * (1 - ty)
                        + (F[j + 1, i] * (1 - tx)
                           + F[j + 1, i + 1] * tx) * ty)
            return interp(U), interp(V)

        def unit(px, py, sign):
            f = field(px, py)
            if f is None:
                return None
            n = np.hypot(f[0], f[1])
            if n < 1e-14:
                return (0.0, 0.0)
            return sign * f[0] / n, sign * f[1] / n

        def trace(seed, sign):
            pts = [tuple(seed)]
            px, py = float(seed[0]), float(seed[1])
            reason = 3  # max steps
            for _ in range(max_steps):
                k1 = unit(px, py, sign)
                if k1 is None:
                    reason = 1
                    break
                if k1 == (0.0, 0.0):
                    reason = 2
                    break
                k2 = unit(px + 0.5 * step * k1[0],
                          py + 0.5 * step * k1[1], sign) or k1
                k3 = unit(px + 0.5 * step * k2[0],
                          py + 0.5 * step * k2[1], sign) or k2
                k4 = unit(px + step * k3[0], py + step * k3[1], sign) or k3
                px += step * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6
                py += step * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6
                if px < x[0] or px > x[-1] or py < y[0] or py > y[-1]:
                    reason = 1
                    break
                pts.append((px, py))
            return np.array(pts), reason

        lines = []
        rows = []
        for si, seed in enumerate(seeds):
            if not (x[0] <= seed[0] <= x[-1]
                    and y[0] <= seed[1] <= y[-1]):
                raise EvalError("streamplot: بذر بیرون دامنه است")
            if direction == "both":
                fwd, rf = trace(seed, 1.0)
                bwd, rb = trace(seed, -1.0)
                line = np.vstack([bwd[::-1], fwd[1:]])
                reason = rf
            else:
                line, reason = trace(
                    seed, 1.0 if direction == "forward" else -1.0)
            length = float(np.sum(np.hypot(np.diff(line[:, 0]),
                                           np.diff(line[:, 1])))) \
                if line.shape[0] > 1 else 0.0
            lines.append(line)
            rows.append([si + 1, seed[0], seed[1], line.shape[0],
                         length, line[-1, 0], line[-1, 1], reason])
        num = lambda v: np.array([[float(v)]])
        fields = ["summary", "columns", "seeds", "step", "direction",
                  "totalLength"]
        info = H["StructArray"](fields, [[{
            "summary": np.array(rows, dtype=float),
            "columns": H["CellArray"]([[
                "seed", "x0", "y0", "points", "length", "xEnd", "yEnd",
                "stopReason(1=boundary,2=stagnation,3=maxSteps)"]]),
            "seeds": seeds,
            "step": num(step),
            "direction": direction,
            "totalLength": num(sum(r[4] for r in rows)),
        }]])
        return H["multi_out"](it, [H["CellArray"]([lines]), info])

    return {"streamplot": (
        streamplot,
        "[lines, info] = streamplot(x, y, U, V, 'Seeds', [0 0])\n"
        "خطوط جریان میدان برداری با انتگرال RK4 روی میدان درون‌یابی‌شدهٔ "
        "دوجمله‌ای و گام طول‌کمانی: lines سلول چندخطی‌ها و info.summary "
        "طول و نقطهٔ پایانی و علت توقف هر خط (مرز/سکون/سقف گام) را "
        "دارد. بذرها با Seeds یا SeedGrid و جهت با Direction است.\n"
        "مثال: [lines, info] = streamplot(-2:0.5:2, -2:0.5:2, "
        "ones(9), zeros(9), 'Seeds', [-2 0])",
        (-1, 2), CAT)}
