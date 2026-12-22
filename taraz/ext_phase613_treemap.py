"""Phase 613: treemap -- squarified treemap layout.

Squarified algorithm (Bruls, Huizing & van Wijk 2000) keeps
rectangle aspect ratios near 1.  Values may be flat, or carry a
parent vector (0 = root) for a hierarchy of any depth; internal
node values are the sum of their leaves and children are laid out
inside the parent rectangle with optional padding.  Slice-and-dice
is available for comparison.  Areas are exactly proportional.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "گرافیک و نمودار داده‌ای"
    OPTS = ["Parent", "Canvas", "Padding", "Algorithm"]

    def vec(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"treemap: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"treemap: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or min(a.shape) != 1:
            raise EvalError(f"treemap: {what} بردار ناتهی است")
        return a.ravel()

    def worst(row_areas, side):
        if not row_areas or side <= 0:
            return np.inf
        s = sum(row_areas)
        return max(side ** 2 * max(row_areas) / s ** 2,
                   s ** 2 / (side ** 2 * min(row_areas)))

    def squarify(items, x, y, w, h, out):
        """items: [(idx, area)] descending; fills out[idx]=(x,y,w,h)."""
        items = list(items)
        while items:
            side = min(w, h)
            row = [items[0]]
            i = 1
            while i < len(items) and worst(
                    [a for _, a in row] + [items[i][1]], side) <= worst(
                    [a for _, a in row], side):
                row.append(items[i])
                i += 1
            row_area = sum(a for _, a in row)
            if w <= h:  # horizontal strip on top
                strip_h = row_area / w
                cx = x
                for idx, area in row:
                    cw = area / strip_h
                    out[idx] = (cx, y + h - strip_h, cw, strip_h)
                    cx += cw
                y, h = y, h - strip_h
            else:  # vertical strip on the left
                strip_w = row_area / h
                cy = y + h
                for idx, area in row:
                    ch = area / strip_w
                    out[idx] = (x, cy - ch, strip_w, ch)
                    cy -= ch
                x, w = x + strip_w, w - strip_w
            items = items[len(row):]

    def slice(items, x, y, w, h, out, vertical=True):
        total = sum(a for _, a in items)
        cursor = x if vertical else y + h
        for idx, area in items:
            frac = area / total
            if vertical:
                cw = w * frac
                out[idx] = (cursor, y, cw, h)
                cursor += cw
            else:
                ch = h * frac
                out[idx] = (x, cursor - ch, w, ch)
                cursor -= ch

    def treemap(it, a):
        if len(a) < 1:
            raise EvalError("treemap: [rects, info] = treemap(values)")
        values = vec(a[0], "values")
        opts = H["name_value"]("treemap", list(a[1:]), OPTS)
        n = values.size
        if n > 10000:
            raise EvalError("treemap: حداکثر 10000 گره")
        if np.any(values < 0) or not np.all(np.isfinite(values)):
            raise EvalError("treemap: values نامنفی و متناهی است")
        parent = vec(opts["Parent"], "Parent").astype(int) \
            if "Parent" in opts else np.zeros(n, dtype=int)
        if parent.size != n or np.any(parent < 0) or np.any(parent > n):
            raise EvalError("treemap: Parent هم‌طول values و میان 0 و n است")
        if np.any(parent == np.arange(1, n + 1)):
            raise EvalError("treemap: گره والد خودش نمی‌شود")
        canvas = vec(opts["Canvas"], "Canvas") if "Canvas" in opts \
            else np.array([1.0, 1.0])
        if canvas.size != 2 or np.any(canvas <= 0):
            raise EvalError("treemap: Canvas برابر [w h] مثبت است")
        padding = float(H["scalar"](opts["Padding"])) \
            if "Padding" in opts else 0.0
        if padding < 0:
            raise EvalError("treemap: Padding نامنفی است")
        algo = H["text_of"](opts["Algorithm"]).strip().lower() \
            if "Algorithm" in opts and H["text_of"](opts["Algorithm"]) \
            else "squarified"
        if algo not in ("squarified", "slice"):
            raise EvalError("treemap: Algorithm یکی از 'squarified' و "
                            "'slice' است")

        children = {0: []}
        for i in range(n):
            children.setdefault(i + 1, [])
            children.setdefault(int(parent[i]), []).append(i + 1)
        # Depths + cycle check by walking up.
        depth = np.zeros(n, dtype=int)
        for i in range(n):
            d, node, guard = 0, i + 1, 0
            while parent[node - 1] != 0:
                node = int(parent[node - 1])
                d += 1
                guard += 1
                if guard > n:
                    raise EvalError("treemap: سلسله‌مراتب چرخه دارد")
            depth[i] = d
        # Effective value: leaves keep theirs, parents sum children.
        eff = values.copy()
        for i in np.argsort(-depth):
            if children[i + 1]:
                eff[i] = sum(eff[c - 1] for c in children[i + 1])
        if not children[0] or sum(eff[c - 1] for c in children[0]) <= 0:
            raise EvalError("treemap: مجموع مقدار ریشه مثبت است")

        rects = {}

        def layout(node_children, x, y, w, h):
            items = [(c, eff[c - 1]) for c in node_children
                     if eff[c - 1] > 0]
            zero = [c for c in node_children if eff[c - 1] <= 0]
            for c in zero:
                rects[c] = (x, y, 0.0, 0.0)
            if not items:
                return
            total = sum(v for _, v in items)
            scaled = [(c, v / total * w * h) for c, v in
                      sorted(items, key=lambda t: -t[1])]
            local = {}
            if algo == "squarified":
                squarify(scaled, x, y, w, h, local)
            else:
                slice(scaled, x, y, w, h, local, vertical=w >= h)
            rects.update(local)
            for c, _ in items:
                if children[c]:
                    rx, ry, rw, rh = local[c]
                    pad = min(padding, rw / 4, rh / 4)
                    layout(children[c], rx + pad, ry + pad,
                           max(rw - 2 * pad, 0), max(rh - 2 * pad, 0))

        layout(children[0], 0.0, 0.0, float(canvas[0]), float(canvas[1]))
        rows = []
        total_root = sum(eff[c - 1] for c in children[0])
        for i in range(n):
            rx, ry, rw, rh = rects.get(i + 1, (0, 0, 0, 0))
            aspect = max(rw, rh) / min(rw, rh) if min(rw, rh) > 0 else np.inf
            rows.append([i + 1, parent[i], values[i], eff[i],
                         eff[i] / total_root, depth[i], rx, ry, rw, rh,
                         aspect])
        table = np.array(rows, dtype=float)
        leaves = np.array([not children[i + 1] for i in range(n)])
        leaf_aspect = table[leaves, 10]
        leaf_aspect = leaf_aspect[np.isfinite(leaf_aspect)]
        num = lambda v: np.array([[float(v)]])
        fields = ["columns", "algorithm", "totalValue", "worstAspect",
                  "meanAspect", "canvasArea", "leafAreaSum", "maxDepth"]
        info = H["StructArray"](fields, [[{
            "columns": H["CellArray"]([[
                "node", "parent", "value", "effectiveValue", "share",
                "depth", "x", "y", "w", "h", "aspect"]]),
            "algorithm": algo,
            "totalValue": num(total_root),
            "worstAspect": num(leaf_aspect.max() if leaf_aspect.size else 0),
            "meanAspect": num(leaf_aspect.mean() if leaf_aspect.size else 0),
            "canvasArea": num(canvas[0] * canvas[1]),
            "leafAreaSum": num(float(np.sum(
                table[leaves, 8] * table[leaves, 9]))),
            "maxDepth": num(depth.max() if n else 0),
        }]])
        return H["multi_out"](it, [table, info])

    return {"treemap": (
        treemap,
        "[rects, info] = treemap(values, 'Parent', parent)\n"
        "چیدمان نقشهٔ درختی squarified (نسبت اضلاع نزدیک یک) با "
        "مساحت دقیقاً متناسب با مقدار؛ Parent سلسله‌مراتب چندسطحی "
        "می‌سازد (0 یعنی ریشه) و فرزندان درون مستطیل والد می‌نشینند. "
        "rects برابر [node parent value effectiveValue share depth x "
        "y w h aspect] و info بدترین و میانگین نسبت اضلاع برگ‌هاست.\n"
        "مثال: [rects, info] = treemap([6 6 4 3 2 2 1])",
        (-1, 2), CAT)}
