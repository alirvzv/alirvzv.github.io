"""Phase 611: ternaryplot -- three-part compositional data.

Rows of A are compositions; they are closed to sum 1 and mapped to
the equilateral triangle (a at the apex, b bottom-left, c
bottom-right).  Also returns the compositional centre (closed
geometric mean), centred log-ratio coordinates, Aitchison distances
to the centre, total variance, and constant-share gridlines for
each component -- the proper Aitchison-geometry summary, not just
the scatter positions.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "گرافیک و نمودار داده‌ای"
    OPTS = ["GridStep", "ZeroReplace"]

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"ternaryplot: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"ternaryplot: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"ternaryplot: {what} ماتریس ناتهی است")
        return a

    def to_xy(comp):
        # a apex (0.5, sqrt3/2), b (0,0), c (1,0)
        x = comp[:, 2] + 0.5 * comp[:, 0]
        y = (np.sqrt(3) / 2) * comp[:, 0]
        return x, y

    def ternaryplot(it, a):
        if len(a) < 1:
            raise EvalError("ternaryplot: [data, info] = ternaryplot(A)")
        A = mat(a[0], "A")
        if A.shape[1] != 3:
            raise EvalError("ternaryplot: A باید n در 3 باشد")
        if A.shape[0] > 100000:
            raise EvalError("ternaryplot: حداکثر 100000 سطر")
        opts = H["name_value"]("ternaryplot", list(a[1:]), OPTS)
        if not np.all(np.isfinite(A)) or np.any(A < 0):
            raise EvalError("ternaryplot: سهم‌ها متناهی و نامنفی‌اند")
        totals = A.sum(axis=1)
        if np.any(totals <= 0):
            raise EvalError("ternaryplot: مجموع هر سطر مثبت است")
        comp = A / totals[:, None]
        grid_step = float(H["scalar"](opts["GridStep"])) \
            if "GridStep" in opts else 0.1
        if not 0 < grid_step < 1:
            raise EvalError("ternaryplot: GridStep میان 0 و 1 است")

        # Zero handling for log-ratios: multiplicative replacement.
        work = comp.copy()
        n_zero = int(np.sum(comp == 0))
        if n_zero:
            delta = float(H["scalar"](opts["ZeroReplace"])) \
                if "ZeroReplace" in opts else 0.001
            if not 0 < delta < 0.1:
                raise EvalError("ternaryplot: ZeroReplace میان 0 و 0.1 است")
            for i in range(work.shape[0]):
                z = work[i] == 0
                if z.any():
                    work[i, z] = delta
                    work[i, ~z] *= (1 - delta * z.sum()) / work[i, ~z].sum()
        logs = np.log(work)
        clr = logs - logs.mean(axis=1, keepdims=True)
        centre_logs = logs.mean(axis=0)
        centre = np.exp(centre_logs - centre_logs.mean())
        centre = centre / centre.sum()
        centre_clr = np.log(centre) - np.log(centre).mean()
        dist = np.sqrt(np.sum((clr - centre_clr) ** 2, axis=1))
        total_var = float(np.mean(dist ** 2))
        x, y = to_xy(comp)
        cx, cy = to_xy(centre.reshape(1, -1))

        # Gridlines: constant share of each component.
        lines = []
        shares = np.arange(grid_step, 1 - 1e-12, grid_step)
        for comp_idx in range(3):
            others = [k for k in range(3) if k != comp_idx]
            for s in shares:
                ends = []
                for t in (0.0, 1.0 - s):
                    row = np.zeros(3)
                    row[comp_idx] = s
                    row[others[0]] = t
                    row[others[1]] = 1 - s - t
                    ends.append(row)
                ex, ey = to_xy(np.array(ends))
                lines.append(np.column_stack(
                    [ex, ey, np.full(2, comp_idx + 1), np.full(2, s)]))

        data = np.column_stack([comp, x, y, clr, dist])
        num = lambda v: np.array([[float(v)]])
        fields = ["columns", "centre", "centreXY", "totalVariance",
                  "meanDistance", "gridlines", "vertices", "nZeros",
                  "n"]
        info = H["StructArray"](fields, [[{
            "columns": H["CellArray"]([[
                "a", "b", "c", "x", "y", "clrA", "clrB", "clrC",
                "aitchisonDist"]]),
            "centre": centre.reshape(1, -1),
            "centreXY": np.array([[cx[0], cy[0]]]),
            "totalVariance": num(total_var),
            "meanDistance": num(dist.mean()),
            "gridlines": H["CellArray"]([lines]),
            "vertices": np.array([[0.5, np.sqrt(3) / 2], [0, 0], [1, 0]]),
            "nZeros": num(n_zero),
            "n": num(A.shape[0]),
        }]])
        return H["multi_out"](it, [data, info])

    return {"ternaryplot": (
        ternaryplot,
        "[data, info] = ternaryplot(A)\n"
        "دادهٔ سه‌تایی ترکیبی: سطرهای A به مجموع یک بسته و به مثلث "
        "متساوی‌الاضلاع نگاشته می‌شوند (a رأس بالا، b چپ، c راست)؛ "
        "data برابر [a b c x y clrA clrB clrC aitchisonDist] و info "
        "مرکز ترکیبی (میانگین هندسی بسته)، واریانس کل آیتچیسون و "
        "خطوط شبکهٔ سهم ثابت را دارد. صفرها با جایگزینی ضربی درمان "
        "می‌شوند.\n"
        "مثال: [data, info] = ternaryplot([1 1 1; 3 1 1; 1 3 1; 1 1 3])",
        (-1, 2), CAT)}
