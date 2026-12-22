"""Phase 604: violinplot -- mirrored KDE violin polygons per group.

Columns of X are groups.  Each group's Gaussian KDE (Silverman
bandwidth unless overridden, optionally trimmed to the data range)
is evaluated on a shared grid, scaled so the widest violin has
half-width 0.4 group spacings, and mirrored into a closed polygon.
Quartiles, median, mean and the inner box (q1..q3) ride along.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "گرافیک و نمودار داده‌ای"
    OPTS = ["Bandwidth", "GridPoints", "Trim", "Width"]

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"violinplot: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"violinplot: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"violinplot: {what} ماتریس ناتهی است")
        return a

    def violinplot(it, a):
        if len(a) < 1:
            raise EvalError("violinplot: [grid, info] = violinplot(X)")
        X = mat(a[0], "X")
        opts = H["name_value"]("violinplot", list(a[1:]), OPTS)
        if min(X.shape) == 1:
            groups = [X.ravel()]
        else:
            if X.shape[1] > 100:
                raise EvalError("violinplot: حداکثر 100 گروه (ستون)")
            groups = [X[:, j] for j in range(X.shape[1])]
        groups = [g[np.isfinite(g)] for g in groups]
        if any(g.size < 2 for g in groups):
            raise EvalError("violinplot: هر گروه دست‌کم دو دادهٔ متناهی "
                            "می‌خواهد")
        grid_n = int(H["scalar"](opts["GridPoints"])) \
            if "GridPoints" in opts else 200
        if grid_n < 20 or grid_n > 2000:
            raise EvalError("violinplot: GridPoints میان 20 و 2000 است")
        trim = bool(H["scalar"](opts["Trim"])) if "Trim" in opts else False
        width = float(H["scalar"](opts["Width"])) if "Width" in opts else 0.4
        if not 0 < width <= 0.5:
            raise EvalError("violinplot: Width میان 0 و 0.5 است")

        bws = []
        for g in groups:
            if "Bandwidth" in opts:
                bw = float(H["scalar"](opts["Bandwidth"]))
                if bw <= 0:
                    raise EvalError("violinplot: Bandwidth مثبت است")
            else:
                sd = g.std(ddof=1)
                iqr = np.percentile(g, 75) - np.percentile(g, 25)
                scale = min(sd, iqr / 1.349) if iqr > 0 else sd
                bw = 0.9 * scale * g.size ** (-0.2) if scale > 0 else 0.0
                if bw <= 0:
                    bw = max((g.max() - g.min()) / 10.0, 1e-6)
            bws.append(bw)
        lo = min(g.min() for g in groups)
        hi = max(g.max() for g in groups)
        pad = 0.0 if trim else 3 * max(bws)
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        grid = np.linspace(lo - pad, hi + pad, grid_n)

        dens = np.zeros((grid_n, len(groups)))
        for j, (g, bw) in enumerate(zip(groups, bws)):
            acc = np.zeros(grid_n)
            for s in range(0, g.size, 2000):
                chunk = g[s:s + 2000]
                z = (grid[:, None] - chunk[None, :]) / bw
                acc += np.exp(-0.5 * z ** 2).sum(axis=1)
            dens[:, j] = acc / (g.size * bw * np.sqrt(2 * np.pi))
            if trim:
                dens[(grid < g.min()) | (grid > g.max()), j] = 0.0
        scale = width / dens.max() if dens.max() > 0 else 0.0
        half = dens * scale

        polygons = []
        rows = []
        for j, g in enumerate(groups):
            cx = j + 1.0
            right = np.column_stack([cx + half[:, j], grid])
            left = np.column_stack([cx - half[::-1, j], grid[::-1]])
            poly = np.vstack([right, left, right[:1]])
            polygons.append(poly)
            q1, med, q3 = np.percentile(g, [25, 50, 75])
            rows.append([cx, g.size, g.min(), q1, med, q3, g.max(),
                         g.mean(), bws[j], dens[:, j].max(),
                         grid[int(np.argmax(dens[:, j]))]])
        num = lambda v: np.array([[float(v)]])
        fields = ["density", "halfWidth", "polygons", "stats",
                  "columns", "centers"]
        info = H["StructArray"](fields, [[{
            "density": dens,
            "halfWidth": half,
            "polygons": H["CellArray"]([polygons]),
            "stats": np.array(rows),
            "columns": H["CellArray"]([[
                "group", "n", "min", "q1", "median", "q3", "max",
                "mean", "bandwidth", "maxDensity", "modeY"]]),
            "centers": np.arange(1, len(groups) + 1).reshape(1, -1)
            .astype(float),
        }]])
        return H["multi_out"](it, [grid.reshape(-1, 1), info])

    return {"violinplot": (
        violinplot,
        "[grid, info] = violinplot(X, 'Trim', 1)\n"
        "دادهٔ نمودار ویولنی هر گروه (ستون‌های X): چگالی کرنل گاوسی "
        "روی شبکهٔ مشترک grid (ستون‌های info.density)، چندضلعی بستهٔ "
        "آینه‌ای هر ویولن در info.polygons و آمار چارک و میانه و مد "
        "در info.stats. پهنای باند Silverman است مگر Bandwidth داده "
        "شود؛ Trim چگالی را به بازهٔ داده می‌بُرد.\n"
        "مثال: [grid, info] = violinplot([1:20; 5:24]')",
        (-1, 2), CAT)}
