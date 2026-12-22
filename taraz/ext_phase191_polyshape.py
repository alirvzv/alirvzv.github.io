"""Phase 191: polyshape -- polygon area, perimeter, centroid,
containment, and boolean intersection/union of simple polygons.

A polyshape value is a StructArray with fields Vertices (Nx2, regions
separated by a NaN row, outer loops counter-clockwise and holes
clockwise), Area, Perimeter, NumRegions and Centroid.  Boolean ops
build the segment arrangement of both operands, extract its faces by
half-edge traversal, classify each face against both polygons and
stitch the selected faces back into boundary loops, so concave,
disjoint and holed results all work.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    EPS = 1e-12

    # ---------------------------------------------------------- helpers
    def _is_shape(v):
        return isinstance(v, StructArray) and "Vertices" in v.fields

    def _clean_region(pts, name):
        """Drop closing/duplicate points; require >=3 distinct vertices."""
        out = []
        for p in pts:
            if not out or abs(p[0] - out[-1][0]) > EPS or \
                    abs(p[1] - out[-1][1]) > EPS:
                out.append((float(p[0]), float(p[1])))
        while len(out) > 1 and abs(out[0][0] - out[-1][0]) <= EPS and \
                abs(out[0][1] - out[-1][1]) <= EPS:
            out.pop()
        if len(out) < 3:
            raise EvalError(
                f"{name}: هر ناحیه دست‌کم 3 رأس متمایز می‌خواهد")
        return out

    def _signed_area(pts):
        s = 0.0
        for i in range(len(pts)):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % len(pts)]
            s += x1 * y2 - x2 * y1
        return 0.5 * s

    def _seg_intersect(p, p2, q, q2):
        """Proper crossing point of segments p-p2 and q-q2, else None.
        Endpoint touches are reported by the caller separately."""
        rx, ry = p2[0] - p[0], p2[1] - p[1]
        sx, sy = q2[0] - q[0], q2[1] - q[1]
        den = rx * sy - ry * sx
        if abs(den) < EPS:
            return None
        t = ((q[0] - p[0]) * sy - (q[1] - p[1]) * sx) / den
        u = ((q[0] - p[0]) * ry - (q[1] - p[1]) * rx) / den
        if EPS < t < 1 - EPS and EPS < u < 1 - EPS:
            return (p[0] + t * rx, p[1] + t * ry)
        return None

    def _on_segment(pt, a, b):
        cross = (pt[0] - a[0]) * (b[1] - a[1]) - \
            (pt[1] - a[1]) * (b[0] - a[0])
        if abs(cross) > 1e-9 * max(1.0, math.hypot(b[0] - a[0],
                                                  b[1] - a[1])):
            return False
        return min(a[0], b[0]) - 1e-9 <= pt[0] <= max(a[0], b[0]) + 1e-9 \
            and min(a[1], b[1]) - 1e-9 <= pt[1] <= max(a[1], b[1]) + 1e-9

    def _check_simple(pts, name):
        n = len(pts)
        for i in range(n):
            a, b = pts[i], pts[(i + 1) % n]
            for j in range(i + 1, n):
                if abs(i - j) <= 1 or (i == 0 and j == n - 1):
                    continue
                c, d = pts[j], pts[(j + 1) % n]
                if _seg_intersect(a, b, c, d) is not None or \
                        _on_segment(c, a, b) or _on_segment(a, c, d):
                    raise EvalError(
                        f"{name}: چندضلعی خودمتقاطع است؛ رأس‌ها را به "
                        "ترتیب مرز بده")

    def _regions_from_vertices(V, name):
        """Nx2 array (NaN rows separate regions) -> list of point lists,
        each normalised counter-clockwise (a solid region)."""
        regions, cur = [], []
        for row in V:
            if np.isnan(row).any():
                if cur:
                    regions.append(cur)
                    cur = []
            else:
                cur.append((float(row[0]), float(row[1])))
        if cur:
            regions.append(cur)
        if not regions:
            raise EvalError(f"{name}: هیچ رأسی داده نشد")
        out = []
        for r in regions:
            r = _clean_region(r, name)
            _check_simple(r, name)
            if abs(_signed_area(r)) < EPS:
                raise EvalError(f"{name}: ناحیه‌ای با مساحت صفر داده شد")
            if _signed_area(r) < 0:
                r = r[::-1]
            out.append(r)
        return out

    def _loops_of(v, name):
        """Any accepted operand -> list of boundary loops with signed
        area (outer CCW positive, holes CW negative).  A polyshape
        struct keeps its loop orientations; raw vertices are solids."""
        if _is_shape(v):
            V = np.asarray(H["as_array"](
                v.data[0][0]["Vertices"]), dtype=float)
            loops, cur = [], []
            for row in list(V) + [[np.nan, np.nan]]:
                if np.isnan(row).any():
                    if cur:
                        loops.append(_clean_region(cur, name))
                        cur = []
                else:
                    cur.append((float(row[0]), float(row[1])))
            return loops
        raise EvalError(
            f"{name}: ورودی باید polyshape باشد؛ نخست با "
            "polyshape(x, y) بسازش")

    def _make_shape(loops):
        """loops: boundary loops (outer CCW, holes CW) -> struct."""
        rows, area, per = [], 0.0, 0.0
        cx = cy = 0.0
        nreg = 0
        for pts in loops:
            a = _signed_area(pts)
            area += a
            if a > 0:
                nreg += 1
            for i in range(len(pts)):
                x1, y1 = pts[i]
                x2, y2 = pts[(i + 1) % len(pts)]
                per += math.hypot(x2 - x1, y2 - y1)
                cr = x1 * y2 - x2 * y1
                cx += (x1 + x2) * cr
                cy += (y1 + y2) * cr
            if rows:
                rows.append([np.nan, np.nan])
            rows.extend([list(p) for p in pts])
        if abs(area) > EPS:
            cent = np.array([[cx / (6 * area), cy / (6 * area)]])
        else:
            cent = np.array([[np.nan, np.nan]])
        verts = np.array(rows, dtype=float) if rows else np.empty((0, 2))
        return StructArray(
            ["Vertices", "Area", "Perimeter", "NumRegions", "Centroid"],
            [[{"Vertices": verts,
               "Area": np.array([[abs(area)]]),
               "Perimeter": np.array([[per]]),
               "NumRegions": np.array([[float(nreg)]]),
               "Centroid": cent}]])

    def _point_in_loops(pt, loops):
        """Even-odd ray casting over all loops (holes subtract)."""
        inside = False
        x, y = pt
        for pts in loops:
            n = len(pts)
            for i in range(n):
                x1, y1 = pts[i]
                x2, y2 = pts[(i + 1) % n]
                if _on_segment(pt, (x1, y1), (x2, y2)):
                    return True
                if (y1 > y) != (y2 > y):
                    xin = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                    if xin > x:
                        inside = not inside
        return inside

    # ------------------------------------------------------- boolean op
    def _boolean(loops_a, loops_b, op):
        segs = []
        for loops in (loops_a, loops_b):
            for pts in loops:
                for i in range(len(pts)):
                    segs.append((pts[i], pts[(i + 1) % len(pts)]))
        # split every segment at crossings and at endpoints lying on it
        splits = [[s[0], s[1]] for s in segs]
        for i, (a, b) in enumerate(segs):
            for j, (c, d) in enumerate(segs):
                if i == j:
                    continue
                hit = _seg_intersect(a, b, c, d)
                if hit is not None:
                    splits[i].append(hit)
                for pt in (c, d):
                    if _on_segment(pt, a, b):
                        splits[i].append(pt)
        # atomic undirected edges, vertices snapped to a grid
        scale = max(1.0, max(max(abs(p[0]), abs(p[1]))
                             for s in segs for p in s))
        snap = 1e-9 * scale

        def key(p):
            return (round(p[0] / snap), round(p[1] / snap))

        verts, edges = {}, set()
        for (a, b), pts in zip(segs, splits):
            dx, dy = b[0] - a[0], b[1] - a[1]
            L2 = dx * dx + dy * dy
            ordered = sorted(
                pts, key=lambda p: ((p[0] - a[0]) * dx +
                                    (p[1] - a[1]) * dy) / L2)
            for p, q in zip(ordered, ordered[1:]):
                kp, kq = key(p), key(q)
                if kp == kq:
                    continue
                verts.setdefault(kp, p)
                verts.setdefault(kq, q)
                edges.add((min(kp, kq), max(kp, kq)))
        # half-edge face traversal: keep the face on the left
        outgoing = {}
        for u, v in edges:
            outgoing.setdefault(u, []).append(v)
            outgoing.setdefault(v, []).append(u)
        for u, lst in outgoing.items():
            lst.sort(key=lambda w: math.atan2(verts[w][1] - verts[u][1],
                                              verts[w][0] - verts[u][0]))
        visited, faces = set(), []
        for u, v in sorted(edges):
            for start in ((u, v), (v, u)):
                if start in visited:
                    continue
                loop, edge = [], start
                while edge not in visited:
                    visited.add(edge)
                    loop.append(verts[edge[0]])
                    a, b = edge
                    lst = outgoing[b]
                    idx = lst.index(a)
                    nxt = lst[(idx - 1) % len(lst)]  # clockwise turn
                    edge = (b, nxt)
                if len(loop) >= 3 and abs(_signed_area(loop)) > EPS:
                    # every traversal loop, CCW or CW: a nested loop
                    # (one polygon inside another, no crossings) shows
                    # up as a CCW loop plus the CW loop of the face
                    # around it, and both are needed for the area
                    # bookkeeping below to cancel correctly
                    faces.append(loop)
        # classify each face by a sample point just inside its longest
        # edge, offset less than the distance to any other segment
        all_segs = [(verts[u], verts[v]) for u, v in edges]

        def sample(loop):
            best, bl = None, -1.0
            for i in range(len(loop)):
                a, b = loop[i], loop[(i + 1) % len(loop)]
                L = math.hypot(b[0] - a[0], b[1] - a[1])
                if L > bl:
                    best, bl = (a, b), L
            (ax, ay), (bx, by) = best
            mx, my = (ax + bx) / 2, (ay + by) / 2
            nx, ny = -(by - ay) / bl, (bx - ax) / bl  # left of CCW edge
            dmin = bl
            for c, d in all_segs:
                if _on_segment((mx, my), c, d):
                    continue
                # distance point->segment
                vx, vy = d[0] - c[0], d[1] - c[1]
                t = max(0.0, min(1.0, ((mx - c[0]) * vx +
                                       (my - c[1]) * vy) /
                                 max(vx * vx + vy * vy, EPS)))
                dmin = min(dmin, math.hypot(mx - c[0] - t * vx,
                                            my - c[1] - t * vy))
            off = min(bl, dmin) / 4.0
            return (mx + off * nx, my + off * ny)

        selected = []
        for loop in faces:
            pt = sample(loop)
            ina = _point_in_loops(pt, loops_a)
            inb = _point_in_loops(pt, loops_b)
            keep = (ina and inb) if op == "intersect" else (ina or inb)
            if keep:
                selected.append(loop)
        # boundary of the selected region: directed edges that are not
        # cancelled by their reverse (shared internal edges and the
        # double-counted nested loops cancel), stitched into loops
        from collections import Counter
        counts = Counter()
        for loop in selected:
            for i in range(len(loop)):
                counts[(key(loop[i]),
                        key(loop[(i + 1) % len(loop)]))] += 1
        boundary = []
        for (u, v), c in counts.items():
            boundary.extend([(u, v)] * max(0, c - counts.get((v, u), 0)))
        nxt_of = {}
        for u, v in boundary:
            nxt_of.setdefault(u, []).append(v)
        loops, used = [], set()
        for e in boundary:
            if e in used:
                continue
            loop, cur = [], e
            while cur not in used:
                used.add(cur)
                loop.append(verts[cur[0]])
                cands = [w for w in nxt_of.get(cur[1], [])
                         if (cur[1], w) not in used]
                if not cands:
                    break
                if len(cands) > 1:  # pinch vertex: sharpest right turn
                    a, b = verts[cur[0]], verts[cur[1]]
                    base = math.atan2(b[1] - a[1], b[0] - a[0])

                    def turn(w):
                        ang = math.atan2(verts[w][1] - b[1],
                                         verts[w][0] - b[0])
                        return (base - ang) % (2 * math.pi)
                    w = min(cands, key=turn)
                else:
                    w = cands[0]
                cur = (cur[1], w)
            if len(loop) >= 3:
                loops.append(loop)
        return loops

    # ------------------------------------------------------------ funcs
    def _vertices_arg(name, a):
        if len(a) == 1:
            V = np.asarray(H["as_array"](a[0]), dtype=float)
            if V.ndim != 2 or V.shape[1] != 2:
                raise EvalError(
                    f"{name}: ماتریس رأس‌ها باید Nx2 باشد (هر سطر [x y])")
            return V
        if len(a) == 2:
            x = np.asarray(H["as_array"](a[0]), dtype=float).ravel()
            y = np.asarray(H["as_array"](a[1]), dtype=float).ravel()
            if x.shape != y.shape:
                raise EvalError(f"{name}: x و y باید هم‌اندازه باشند")
            return np.column_stack([x, y])
        raise EvalError(f"{name}: polyshape(x, y) یا polyshape(P)")

    def polyshape(it, a):
        V = _vertices_arg("polyshape", a)
        if np.isinf(V).any():
            raise EvalError("polyshape: رأس‌ها باید متناهی باشند "
                            "(NaN فقط جداکنندهٔ ناحیه‌هاست)")
        return _make_shape(_regions_from_vertices(V, "polyshape"))

    def _measure(name, field):
        def fn(it, a):
            if len(a) == 1 and _is_shape(a[0]):
                return np.array(a[0].data[0][0][field], dtype=float)
            if name == "polyarea" and len(a) in (1, 2):
                V = _vertices_arg(name, a)
                return np.array([[sum(_signed_area(r) for r in
                                       _regions_from_vertices(V, name))]])
            raise EvalError(f"{name}: یک polyshape می‌خواهد")
        return fn

    def _bool_fn(name, op):
        def fn(it, a):
            if len(a) != 2:
                raise EvalError(f"{name}: دو polyshape می‌خواهد")
            la = _loops_of(a[0], name)
            lb = _loops_of(a[1], name)
            return _make_shape(_boolean(la, lb, op))
        return fn

    def polycontains(it, a):
        if len(a) != 3:
            raise EvalError("polycontains: polycontains(P, xq, yq)")
        loops = _loops_of(a[0], "polycontains")
        x = np.asarray(H["as_array"](a[1]), dtype=float)
        y = np.asarray(H["as_array"](a[2]), dtype=float)
        if x.shape != y.shape:
            raise EvalError("polycontains: xq و yq باید هم‌اندازه باشند")
        out = np.zeros(x.shape, dtype=bool)
        for idx in np.ndindex(x.shape):
            out[idx] = _point_in_loops((x[idx], y[idx]), loops)
        return out

    cat = "جعبه‌ابزار مهندسی صنایع"
    return {
        "polyshape": (polyshape,
            "P = polyshape(x, y)  یا  P = polyshape(V)\n"
            "چندضلعی ساده از رأس‌های به‌ترتیب مرز؛ V ماتریس Nx2 است و سطر NaN ناحیه‌ها را جدا می‌کند. خروجی ساختار Vertices و Area و Perimeter و NumRegions و Centroid است؛ جهت هر ناحیه خودکار پادساعتگرد می‌شود و چندضلعی خودمتقاطع خطاست.\n"
            "مثال: P = polyshape([0 2 2 0], [0 0 1 1]); a = P.Area",
            (-1, 1), cat),
        "polyarea": (_measure("polyarea", "Area"),
            "a = polyarea(P)  یا  a = polyarea(x, y)\n"
            "مساحت چندضلعی (مجموع ناحیه‌ها منهای سوراخ‌ها) با فرمول بندکفشی؛ برای polyshape همان فیلد Area است.\n"
            "مثال: a = polyarea([0 3 0], [0 0 4])",
            (-1, 1), cat),
        "polyperimeter": (_measure("polyperimeter", "Perimeter"),
            "p = polyperimeter(P)\n"
            "محیط چندضلعی: مجموع طول همهٔ مرزها (بیرونی و سوراخ‌ها).\n"
            "مثال: p = polyperimeter(polyshape([0 3 3 0], [0 0 4 4]))",
            (1, 1), cat),
        "polycentroid": (_measure("polycentroid", "Centroid"),
            "c = polycentroid(P)\n"
            "مرکز هندسی (مرکز جرم ورق یکنواخت) چندضلعی به صورت [x y].\n"
            "مثال: c = polycentroid(polyshape([0 2 2 0], [0 0 2 2]))",
            (1, 1), cat),
        "polyintersect": (_bool_fn("polyintersect", "intersect"),
            "P = polyintersect(A, B)\n"
            "اشتراک دو polyshape (مقعر و چندناحیه‌ای و سوراخ‌دار هم می‌شود)؛ اگر اشتراکی نباشد Area صفر و Vertices خالی است.\n"
            "مثال: P = polyintersect(polyshape([0 2 2 0],[0 0 2 2]), polyshape([1 3 3 1],[1 1 3 3])); a = P.Area",
            (2, 1), cat),
        "polyunion": (_bool_fn("polyunion", "union"),
            "P = polyunion(A, B)\n"
            "اجتماع دو polyshape؛ ناحیه‌های جدا NumRegions را بالا می‌برند و محصور شدن کامل یکی در دیگری سوراخ نمی‌سازد.\n"
            "مثال: P = polyunion(polyshape([0 2 2 0],[0 0 2 2]), polyshape([1 3 3 1],[0 0 2 2])); a = P.Area",
            (2, 1), cat),
        "polycontains": (polycontains,
            "tf = polycontains(P, xq, yq)\n"
            "برای هر نقطهٔ پرسش (هم‌اندازهٔ xq و yq) منطقی می‌دهد که درون چندضلعی هست یا نه؛ نقطهٔ روی مرز درون شمرده می‌شود و سوراخ بیرون است.\n"
            "مثال: tf = polycontains(polyshape([0 2 2 0],[0 0 2 2]), [1 5], [1 1])",
            (3, 1), cat),
    }
