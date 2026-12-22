"""Phase 462: fem2d -- two-dimensional triangular finite elements.

Solves -div(k grad u) + c u = f on a rectangle [ax,bx] x [ay,by]
with a constant Dirichlet value on the whole boundary, using P1
triangular elements on a structured mesh (each rectangle cell split
along one diagonal) and a sparse direct solve.  k and c are scalars;
f is a scalar, a matrix of nodal values (ny+1 rows x nx+1 columns,
row 1 at y = ay), or a handle @(x, y) ... evaluated at the nodes.
Loads use the three-point centroid rule per element, exact for the
linear shape functions times a linear f.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def scalar(v, what):
        a = H["as_array"](v) if not isinstance(v, str) else None
        if a is None or not isinstance(a, np.ndarray) or a.size != 1 \
                or np.iscomplexobj(a):
            raise EvalError(f"fem2d: {what} باید اسکالر حقیقی باشد")
        return float(np.asarray(a, dtype=float).ravel()[0])

    def fem2d(it, a):
        if len(a) < 7 or len(a) % 2 == 0:
            raise EvalError(
                "fem2d هفت تا نه ورودی می‌خواهد: [X, Y, U, info] = "
                "fem2d(ax, bx, ay, by, nx, ny, f) و اختیاری k و c و "
                "مقدار مرزی با گزینه‌های 'k' و 'c' و 'bc'")
        ax, bx = scalar(a[0], "ax"), scalar(a[1], "bx")
        ay, by = scalar(a[2], "ay"), scalar(a[3], "by")
        nxf, nyf = scalar(a[4], "nx"), scalar(a[5], "ny")
        if not bx > ax or not by > ay:
            raise EvalError("fem2d: باید bx>ax و by>ay باشد")
        if nxf != int(nxf) or nyf != int(nyf) \
                or not 2 <= nxf <= 400 or not 2 <= nyf <= 400:
            raise EvalError("fem2d: nx و ny شمار تقسیم‌ها در هر "
                            "راستا، عدد صحیح میان 2 و 400‌اند")
        nx, ny = int(nxf), int(nyf)
        opts = H["name_value"]("fem2d", a[7:], ["k", "c", "bc"])
        k = scalar(opts["k"], "k") if "k" in opts else 1.0
        c = scalar(opts["c"], "c") if "c" in opts else 0.0
        bc = scalar(opts["bc"], "bc") if "bc" in opts else 0.0
        if k <= 0:
            raise EvalError("fem2d: k باید مثبت باشد")
        if c < 0:
            raise EvalError("fem2d: c باید نامنفی باشد")

        xs = np.linspace(ax, bx, nx + 1)
        ys = np.linspace(ay, by, ny + 1)
        X, Y = np.meshgrid(xs, ys)
        # Nodal f, shape (ny+1, nx+1), row 0 at y = ay.
        fv = a[6]
        if isinstance(fv, np.ndarray) or isinstance(fv, (int, float)):
            fa = np.asarray(H["as_array"](fv), dtype=float)
            if fa.size == 1:
                F = np.full((ny + 1, nx + 1), float(fa.ravel()[0]))
            elif fa.shape == (ny + 1, nx + 1):
                F = fa.copy()
            else:
                raise EvalError(
                    "fem2d: f اسکالر، ماتریس گرهی (ny+1)x(nx+1)، "
                    "یا دستگیرهٔ @(x,y) است")
        else:
            F = np.empty((ny + 1, nx + 1))
            for j in range(ny + 1):
                for i in range(nx + 1):
                    try:
                        if isinstance(fv, str):
                            out = it.call_named(
                                fv, [np.array([[xs[i]]]),
                                     np.array([[ys[j]]])], 1)
                        else:
                            out = it.call_handle(
                                fv, [np.array([[xs[i]]]),
                                     np.array([[ys[j]]])], 1)
                    except AttributeError:
                        raise EvalError(
                            "fem2d: f اسکالر، ماتریس گرهی، یا "
                            "دستگیرهٔ @(x,y) است") from None
                    F[j, i] = scalar(out, "مقدار f(x,y)")
        if not np.all(np.isfinite(F)):
            raise EvalError("fem2d: f باید متناهی باشد")

        hx = (bx - ax) / nx
        hy = (by - ay) / ny

        def nid(i, j):
            return j * (nx + 1) + i

        # Two triangles per cell: (SW, SE, NE) and (SW, NE, NW).
        tris = []
        for j in range(ny):
            for i in range(nx):
                sw, se = nid(i, j), nid(i + 1, j)
                nw, ne = nid(i, j + 1), nid(i + 1, j + 1)
                tris.append((sw, se, ne))
                tris.append((sw, ne, nw))
        px = X.ravel()
        py = Y.ravel()
        pf = F.ravel()
        rows, cols, vals = [], [], []
        rhs = np.zeros((nx + 1) * (ny + 1))
        for tri in tris:
            x0, x1, x2 = (px[t] for t in tri)
            y0, y1, y2 = (py[t] for t in tri)
            det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            area = 0.5 * abs(det)
            # Gradients of the three P1 shape functions.
            gx = np.array([y1 - y2, y2 - y0, y0 - y1]) / det
            gy = np.array([x2 - x1, x0 - x2, x1 - x0]) / det
            ke = k * area * (np.outer(gx, gx) + np.outer(gy, gy))
            if c > 0:
                ke = ke + c * area / 12.0 * (np.ones((3, 3))
                                             + np.eye(3))
            fbar = np.mean([pf[t] for t in tri])
            fe = fbar * area / 3.0
            for r in range(3):
                rhs[tri[r]] += fe
                for s in range(3):
                    rows.append(tri[r])
                    cols.append(tri[s])
                    vals.append(ke[r, s])

        from scipy import sparse
        from scipy.sparse import linalg as spla
        nnode = (nx + 1) * (ny + 1)
        A = sparse.csr_matrix((vals, (rows, cols)),
                              shape=(nnode, nnode))
        boundary = np.zeros(nnode, dtype=bool)
        for i in range(nx + 1):
            boundary[nid(i, 0)] = boundary[nid(i, ny)] = True
        for j in range(ny + 1):
            boundary[nid(0, j)] = boundary[nid(nx, j)] = True
        free = ~boundary
        u = np.full(nnode, bc)
        rhs_free = rhs[free] - A[free][:, boundary] @ u[boundary]
        try:
            u[free] = spla.spsolve(A[free][:, free].tocsc(), rhs_free)
        except Exception:
            raise EvalError("fem2d: حل دستگاه تنک ناکام ماند") \
                from None
        if not np.all(np.isfinite(u)):
            raise EvalError("fem2d: حل دستگاه تنک ناکام ماند")
        U = u.reshape(ny + 1, nx + 1)

        fields = ["nNodes", "nElements", "hx", "hy", "maxU", "minU",
                  "centerU"]
        row = {
            "nNodes": num(nnode),
            "nElements": num(len(tris)),
            "hx": num(hx),
            "hy": num(hy),
            "maxU": num(np.max(U)),
            "minU": num(np.min(U)),
            "centerU": num(U[ny // 2, nx // 2]) if nx % 2 == 0
            and ny % 2 == 0 else num(np.nan),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [X, Y, U, info])

    return {"fem2d": (
        fem2d,
        "[X, Y, U, info] = fem2d(ax, bx, ay, by, nx, ny, f, ...)\n"
        "المان محدود مثلثی P1 برای ‎-div(k grad u) + c u = f‎ روی "
        "مستطیل [ax,bx]×[ay,by] با مقدار مرزی ثابت bc روی همهٔ "
        "مرز و مش ساخت‌یافتهٔ nx×ny سلول (هر سلول دو مثلث). f "
        "اسکالر، ماتریس مقادیر گرهی (ny+1)×(nx+1) با سطر نخست در "
        "y=ay، یا دستگیرهٔ @(x,y) است؛ گزینه‌ها: 'k' (پیش‌فرض 1)، "
        "'c' (پیش‌فرض 0)، 'bc' (پیش‌فرض 0). info شمار گره و المان، "
        "گام‌ها و بیشینه و کمینه و مقدار مرکز را می‌دهد.\n"
        "مثال: [X, Y, U, info] = fem2d(0, 1, 0, 1, 24, 24, 1)",
        (-1, 4), "حساب عددی")}
