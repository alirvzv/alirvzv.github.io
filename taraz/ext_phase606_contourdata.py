"""Phase 606: contourdata -- marching-squares contour lines.

Extracts iso-line segments of Z(x,y) at requested levels with linear
edge interpolation (asymptotic-decider-free standard case table,
saddle cells resolved by the cell-centre mean), stitches segments
into polylines, and reports per-level total length, closed-loop
count and enclosed area (shoelace).  Z is rows=y, columns=x, as in
MATLAB contour(x, y, Z).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "گرافیک و نمودار داده‌ای"
    OPTS = ["Levels"]

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"contourdata: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"contourdata: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"contourdata: {what} ماتریس ناتهی است")
        return a

    def segments_at(x, y, Z, level):
        segs = []
        ny, nx = Z.shape
        for j in range(ny - 1):
            for i in range(nx - 1):
                # corners: bl, br, tr, tl
                vals = [Z[j, i], Z[j, i + 1], Z[j + 1, i + 1], Z[j + 1, i]]
                if not all(np.isfinite(vals)):
                    continue
                xs = [x[i], x[i + 1], x[i + 1], x[i]]
                ys = [y[j], y[j], y[j + 1], y[j + 1]]
                code = sum((1 << k) for k in range(4) if vals[k] >= level)
                if code in (0, 15):
                    continue
                # edge crossing points: 0 bottom,1 right,2 top,3 left
                edges = [(0, 1), (1, 2), (3, 2), (0, 3)]
                pts = {}
                for e, (p, q) in enumerate(edges):
                    if (vals[p] >= level) != (vals[q] >= level):
                        t = (level - vals[p]) / (vals[q] - vals[p])
                        pts[e] = (xs[p] + t * (xs[q] - xs[p]),
                                  ys[p] + t * (ys[q] - ys[p]))
                keys = sorted(pts)
                if len(keys) == 2:
                    segs.append((pts[keys[0]], pts[keys[1]]))
                elif len(keys) == 4:
                    centre = float(np.mean(vals))
                    # Pair so the centre's side stays connected.
                    if (code in (5,) and centre >= level) or \
                            (code in (10,) and centre < level):
                        pairs = [(0, 1), (2, 3)]
                    else:
                        pairs = [(3, 0), (1, 2)]
                    for p, q in pairs:
                        segs.append((pts[p], pts[q]))
        return segs

    def stitch(segs):
        """Join segments sharing endpoints into polylines."""
        def key(p):
            return (round(p[0], 9), round(p[1], 9))
        pool = list(segs)
        lines = []
        while pool:
            p0, p1 = pool.pop()
            line = [p0, p1]
            grew = True
            while grew:
                grew = False
                for idx in range(len(pool)):
                    s = pool[idx]
                    if key(s[0]) == key(line[-1]):
                        line.append(s[1])
                    elif key(s[1]) == key(line[-1]):
                        line.append(s[0])
                    elif key(s[1]) == key(line[0]):
                        line.insert(0, s[0])
                    elif key(s[0]) == key(line[0]):
                        line.insert(0, s[1])
                    else:
                        continue
                    pool.pop(idx)
                    grew = True
                    break
            lines.append(np.array(line, dtype=float))
        return lines

    def contourdata(it, a):
        if len(a) < 3:
            raise EvalError("contourdata: [segments, info] = "
                            "contourdata(x, y, Z, levels)")
        x = mat(a[0], "x").ravel()
        y = mat(a[1], "y").ravel()
        Z = mat(a[2], "Z")
        rest = list(a[3:])
        opts = {}
        if rest and H["text_of"](rest[0]) is not None:
            opts = H["name_value"]("contourdata", rest, OPTS)
            levels = mat(opts["Levels"], "Levels").ravel() \
                if "Levels" in opts else None
        elif rest:
            levels = mat(rest[0], "levels").ravel()
            if len(rest) > 1:
                opts = H["name_value"]("contourdata", rest[1:], OPTS)
        else:
            levels = None
        if Z.shape != (y.size, x.size):
            raise EvalError("contourdata: Z باید numel(y) در numel(x) باشد")
        if x.size < 2 or y.size < 2 or max(Z.shape) > 1000:
            raise EvalError("contourdata: شبکه دست‌کم 2x2 و حداکثر 1000 است")
        if np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
            raise EvalError("contourdata: x و y صعودی‌اند")
        if levels is None:
            finite = Z[np.isfinite(Z)]
            if finite.size == 0:
                raise EvalError("contourdata: دادهٔ متناهی نیست")
            levels = np.linspace(finite.min(), finite.max(), 12)[1:-1]
        if levels.size == 0 or levels.size > 200 \
                or not np.all(np.isfinite(levels)):
            raise EvalError("contourdata: levels بردار متناهی 1 تا 200 عضوی است")
        levels = np.unique(levels)

        seg_rows = []
        all_lines = []
        per_level = []
        for li, level in enumerate(levels):
            segs = segments_at(x, y, Z, float(level))
            for p, q in segs:
                seg_rows.append([p[0], p[1], q[0], q[1], li + 1, level])
            lines = stitch(segs)
            total_len = 0.0
            closed = 0
            area = 0.0
            for line in lines:
                total_len += float(np.sum(np.hypot(
                    np.diff(line[:, 0]), np.diff(line[:, 1]))))
                if line.shape[0] > 3 and np.allclose(
                        line[0], line[-1], atol=1e-9):
                    closed += 1
                    area += abs(0.5 * float(np.sum(
                        line[:-1, 0] * line[1:, 1]
                        - line[1:, 0] * line[:-1, 1])))
                all_lines.append(np.column_stack(
                    [line, np.full(line.shape[0], li + 1),
                     np.full(line.shape[0], level)]))
            per_level.append([level, len(segs), len(lines), closed,
                              total_len, area])
        segments = np.array(seg_rows, dtype=float) if seg_rows \
            else np.zeros((0, 6))
        num = lambda v: np.array([[float(v)]])
        fields = ["levels", "polylines", "perLevel", "columns",
                  "totalSegments"]
        info = H["StructArray"](fields, [[{
            "levels": levels.reshape(1, -1),
            "polylines": H["CellArray"]([all_lines])
            if all_lines else H["CellArray"]([[np.zeros((0, 4))]]),
            "perLevel": np.array(per_level, dtype=float),
            "columns": H["CellArray"]([[
                "level", "segments", "polylines", "closedLoops",
                "totalLength", "enclosedArea"]]),
            "totalSegments": num(segments.shape[0]),
        }]])
        return H["multi_out"](it, [segments, info])

    return {"contourdata": (
        contourdata,
        "[segments, info] = contourdata(x, y, Z, levels)\n"
        "خطوط تراز سطح Z(x,y) با marching squares و درون‌یابی خطی روی "
        "لبه‌ها: segments برابر [x1 y1 x2 y2 levelIdx level]، "
        "info.polylines خط‌های به‌هم‌دوخته‌شده و info.perLevel طول کل "
        "و شمار حلقه‌های بسته و مساحت محصور هر تراز است. سطرهای Z "
        "متناظر y و ستون‌ها متناظر x است.\n"
        "مثال: [s, info] = contourdata(-2:0.1:2, -2:0.1:2, "
        "meshgrid(-2:0.1:2).^2 + meshgrid(-2:0.1:2)'.^2, 1)",
        (-1, 2), CAT)}
