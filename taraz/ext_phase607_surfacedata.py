"""Phase 607: surfacedata -- surface geometry from a height grid.

Vertex normals from central-difference gradients, slope/aspect,
triangulated surface area, trapezoidal volume under the surface,
extrema locations, and mean/Gaussian curvature from the standard
graph-surface formulas.  Input is surfacedata(x, y, Z) or
surfacedata(Z) on a unit grid; Z rows are y, columns x.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "گرافیک و نمودار داده‌ای"

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"surfacedata: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"surfacedata: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"surfacedata: {what} ماتریس ناتهی است")
        return a

    def surfacedata(it, a):
        if len(a) == 1:
            Z = mat(a[0], "Z")
            x = np.arange(1, Z.shape[1] + 1, dtype=float)
            y = np.arange(1, Z.shape[0] + 1, dtype=float)
        elif len(a) == 3:
            x = mat(a[0], "x").ravel()
            y = mat(a[1], "y").ravel()
            Z = mat(a[2], "Z")
        else:
            raise EvalError("surfacedata: [vertices, info] = "
                            "surfacedata(x, y, Z) یا surfacedata(Z)")
        if Z.shape != (y.size, x.size):
            raise EvalError("surfacedata: Z باید numel(y) در numel(x) باشد")
        if min(Z.shape) < 2 or max(Z.shape) > 1000:
            raise EvalError("surfacedata: شبکه دست‌کم 2x2 و حداکثر 1000 است")
        if np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
            raise EvalError("surfacedata: x و y صعودی‌اند")
        if not np.all(np.isfinite(Z)):
            raise EvalError("surfacedata: Z باید سراسر متناهی باشد")

        zy, zx = np.gradient(Z, y, x)
        # Second derivatives for curvature.
        zxx = np.gradient(zx, x, axis=1)
        zyy = np.gradient(zy, y, axis=0)
        zxy = np.gradient(zx, y, axis=0)
        norm = np.sqrt(1 + zx ** 2 + zy ** 2)
        nx, ny, nz = -zx / norm, -zy / norm, 1.0 / norm
        slope = np.degrees(np.arctan(np.hypot(zx, zy)))
        aspect = (np.degrees(np.arctan2(-zy, -zx)) + 360) % 360
        mean_curv = ((1 + zy ** 2) * zxx - 2 * zx * zy * zxy
                     + (1 + zx ** 2) * zyy) / (2 * norm ** 3)
        gauss_curv = (zxx * zyy - zxy ** 2) / norm ** 4

        # Triangulated area: two triangles per cell.
        X, Y = np.meshgrid(x, y)
        p00 = np.stack([X[:-1, :-1], Y[:-1, :-1], Z[:-1, :-1]], -1)
        p01 = np.stack([X[:-1, 1:], Y[:-1, 1:], Z[:-1, 1:]], -1)
        p10 = np.stack([X[1:, :-1], Y[1:, :-1], Z[1:, :-1]], -1)
        p11 = np.stack([X[1:, 1:], Y[1:, 1:], Z[1:, 1:]], -1)

        def tri_area(u, v, w):
            return 0.5 * np.linalg.norm(np.cross(v - u, w - u), axis=-1)
        area = float(tri_area(p00, p01, p11).sum()
                     + tri_area(p00, p11, p10).sum())
        plan_area = float((x[-1] - x[0]) * (y[-1] - y[0]))
        volume = float(np.trapz(np.trapz(Z, x, axis=1), y))

        imin = np.unravel_index(int(np.argmin(Z)), Z.shape)
        imax = np.unravel_index(int(np.argmax(Z)), Z.shape)
        vertices = np.column_stack([
            X.ravel(), Y.ravel(), Z.ravel(), nx.ravel(), ny.ravel(),
            nz.ravel(), slope.ravel(), aspect.ravel(),
            mean_curv.ravel(), gauss_curv.ravel()])
        num = lambda v: np.array([[float(v)]])
        fields = ["columns", "surfaceArea", "planArea", "areaRatio",
                  "volume", "meanHeight", "zMin", "zMinAt", "zMax",
                  "zMaxAt", "meanSlopeDeg", "maxSlopeDeg",
                  "meanCurvature", "faces", "roughness"]
        info = H["StructArray"](fields, [[{
            "columns": H["CellArray"]([[
                "x", "y", "z", "nx", "ny", "nz", "slopeDeg",
                "aspectDeg", "meanCurvature", "gaussianCurvature"]]),
            "surfaceArea": num(area),
            "planArea": num(plan_area),
            "areaRatio": num(area / plan_area if plan_area else 0),
            "volume": num(volume),
            "meanHeight": num(Z.mean()),
            "zMin": num(Z.min()),
            "zMinAt": np.array([[x[imin[1]], y[imin[0]]]]),
            "zMax": num(Z.max()),
            "zMaxAt": np.array([[x[imax[1]], y[imax[0]]]]),
            "meanSlopeDeg": num(slope.mean()),
            "maxSlopeDeg": num(slope.max()),
            "meanCurvature": num(mean_curv.mean()),
            "faces": num(2 * (Z.shape[0] - 1) * (Z.shape[1] - 1)),
            "roughness": num(Z.std()),
        }]])
        return H["multi_out"](it, [vertices, info])

    return {"surfacedata": (
        surfacedata,
        "[vertices, info] = surfacedata(x, y, Z)\n"
        "هندسهٔ سطح سه‌بعدی از شبکهٔ ارتفاع: vertices برابر [x y z nx "
        "ny nz slopeDeg aspectDeg meanCurvature gaussianCurvature] با "
        "نرمال‌های واحد، و info مساحت سطح مثلث‌بندی‌شده، حجم زیر سطح "
        "(ذوزنقه‌ای)، مکان کمینه و بیشینه و شیب میانگین را دارد. "
        "surfacedata(Z) شبکهٔ واحد می‌گیرد.\n"
        "مثال: [v, info] = surfacedata(0:0.5:2, 0:0.5:2, "
        "[0 0.5 1 1.5 2; 0 0.5 1 1.5 2; 0 0.5 1 1.5 2; "
        "0 0.5 1 1.5 2; 0 0.5 1 1.5 2])",
        (-1, 2), CAT)}
