"""Phase 189: cubic smoothing spline (csaps).

pp = csaps(x, y[, p])           pp-form struct (usable with fnval/ppval)
values = csaps(x, y, p, xx)     smoothed values at xx
pp = csaps(x, y, p, [], w)      observation weights w

Minimises  p * sum_i w_i (y_i - f(x_i))^2 + (1-p) * integral f''(t)^2 dt
over cubic splines with knots at x. p = 1 interpolates (the natural
cubic interpolant, minimum roughness among interpolants), p = 0 is the
weighted least-squares line; the default p = 1/(1 + h^3/6) with h the
mean spacing, as in MATLAB. Solved in a B-spline basis with the exact
second-derivative Gram matrix as penalty.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def mat(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد")
        if not isinstance(a, np.ndarray) or a.ndim != 2:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد")
        if np.iscomplexobj(a):
            raise EvalError(f"{name}: داده باید حقیقی باشد")
        a = a.astype(float)
        if a.size and not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: دادهٔ گمشده یا نامتناهی پذیرفته نیست")
        return a

    def is_empty(v):
        try:
            arr = H["as_array"](v)
        except EvalError:
            return False
        return isinstance(arr, np.ndarray) and arr.size == 0

    def csaps(it, a):
        if not 2 <= len(a) <= 5:
            raise EvalError("csaps دو تا پنج ورودی می‌خواهد: pp = "
                            "csaps(x, y, p, xx, w)")
        x = mat("csaps", a[0])
        y = mat("csaps", a[1])
        if min(x.shape) != 1 or min(y.shape) != 1:
            raise EvalError("csaps: x و y بردارند")
        x, y = x.ravel(), y.ravel()
        n = len(x)
        if len(y) != n:
            raise EvalError("csaps: طول x و y برابر نیست")
        if n < 2:
            raise EvalError("csaps: دست‌کم دو نقطه لازم است")
        if np.any(np.diff(x) <= 0):
            raise EvalError("csaps: x باید اکیداً صعودی باشد")
        p = None
        if len(a) >= 3 and not is_empty(a[2]):
            p = float(H["scalar"](a[2]))
            if not 0 <= p <= 1:
                raise EvalError("csaps: p میان 0 و 1 است")
        if p is None:
            h = float(np.mean(np.diff(x)))
            p = 1.0 / (1.0 + h ** 3 / 6.0)
        xx = None
        if len(a) >= 4 and not is_empty(a[3]):
            xx = mat("csaps", a[3])
        w = np.ones(n)
        if len(a) >= 5 and not is_empty(a[4]):
            w = mat("csaps", a[4]).ravel()
            if len(w) != n or np.any(w <= 0):
                raise EvalError("csaps: w بردار وزن‌های مثبت به طول x است")

        from scipy.interpolate import BSpline
        # clamped cubic B-spline basis with knots at the data sites
        t = np.concatenate([[x[0]] * 3, x, [x[-1]] * 3])
        nb = len(t) - 4
        B = BSpline.design_matrix(x, t, 3, extrapolate=False).toarray()
        # penalty P_ij = integral B_i'' B_j'' (exact Gauss quadrature:
        # B'' is piecewise linear, so 2 points per interval suffice)
        P = np.zeros((nb, nb))
        gx, gw = np.polynomial.legendre.leggauss(2)
        basis2 = [BSpline(t, np.eye(nb)[i], 3).derivative(2)
                  for i in range(nb)]
        for s in range(n - 1):
            lo, hi = x[s], x[s + 1]
            pts = 0.5 * (lo + hi) + 0.5 * (hi - lo) * gx
            D2 = np.array([b(pts) for b in basis2])     # nb x 2
            P += 0.5 * (hi - lo) * (D2 * gw) @ D2.T

        if p == 0:
            # weighted least-squares line, as a degenerate spline
            D = np.column_stack([np.ones(n), x])
            sw = np.sqrt(w)
            coef, *_ = np.linalg.lstsq(D * sw[:, None], y * sw, rcond=None)
            pp = _pp_from_line(H, x, coef[0], coef[1])
            return _finish(H, pp, xx)
        if p == 1:
            # min c'Pc subject to Bc = y  (KKT system)
            KKT = np.block([[P, B.T], [B, np.zeros((n, n))]])
            rhs = np.concatenate([np.zeros(nb), y])
            try:
                sol = np.linalg.solve(KKT, rhs)
            except np.linalg.LinAlgError:
                sol = np.linalg.lstsq(KKT, rhs, rcond=None)[0]
            c = sol[:nb]
        else:
            A_mat = p * (B * w[:, None]).T @ B + (1 - p) * P
            rhs = p * (B * w[:, None]).T @ y
            try:
                c = np.linalg.solve(A_mat, rhs)
            except np.linalg.LinAlgError:
                raise EvalError("csaps: دستگاه هموارسازی تکین شد")
        spl = BSpline(t, c, 3, extrapolate=True)
        pp = _pp_from_spline(H, x, spl)
        return _finish(H, pp, xx)

    def _pp_from_spline(H, x, spl):
        # Taylor coefficients of each piece about its left break,
        # recovered from values at the piece midpoint (where every
        # derivative is unambiguous)
        rows = []
        d1, d2, d3 = spl.derivative(1), spl.derivative(2), spl.derivative(3)
        for s in range(len(x) - 1):
            mid = 0.5 * (x[s] + x[s + 1])
            d = mid - x[s]
            f0, f1, f2, f3 = spl(mid), d1(mid), d2(mid), d3(mid)
            rows.append([f3 / 6,
                         (f2 - f3 * d) / 2,
                         f1 - f2 * d + f3 * d ** 2 / 2,
                         f0 - f1 * d + f2 * d ** 2 / 2 - f3 * d ** 3 / 6])
        return _make_pp(H, x, np.array(rows))

    def _pp_from_line(H, x, intercept, slope):
        rows = [[0.0, 0.0, slope, intercept + slope * x[s]]
                for s in range(len(x) - 1)]
        return _make_pp(H, x, np.array(rows))

    def _make_pp(H, breaks, coefs):
        return StructArray(
            ["form", "breaks", "coefs", "pieces", "order", "dim"],
            [[{"form": "pp",
               "breaks": breaks.reshape(1, -1),
               "coefs": coefs,
               "pieces": np.array([[float(len(breaks) - 1)]]),
               "order": np.array([[4.0]]),
               "dim": np.array([[1.0]])}]])

    def _finish(H, pp, xx):
        if xx is None:
            return pp
        f = pp.data[0][0]
        breaks, coefs = f["breaks"].ravel(), f["coefs"]
        q = xx.ravel()
        idx = np.clip(np.searchsorted(breaks, q, side="right") - 1,
                      0, len(breaks) - 2)
        dx = q - breaks[idx]
        vals = ((coefs[idx, 0] * dx + coefs[idx, 1]) * dx
                + coefs[idx, 2]) * dx + coefs[idx, 3]
        return vals.reshape(xx.shape)

    return {
        "csaps": (csaps,
                  "pp = csaps(x, y, p)  |  values = csaps(x, y, p, xx)\n"
                  "اسپلاین مکعبی هموارساز: p*Σw(y-f)^2 + (1-p)∫f''^2 را "
                  "کمینه می‌کند؛ p=1 درون‌یابی و p=0 خط کمترین مربعات است. "
                  "خروجی ساختار pp است و با fnval ارزیابی می‌شود؛ با xx "
                  "مقدارهای هموارشده در xx برمی‌گردد.\n"
                  "مثال: pp = csaps(0:5, [0 1 0.5 2 1.5 3], 0.9); v = fnval(pp, 2.5)",
                  (5, 1), "درون‌یابی و برازش"),
    }
