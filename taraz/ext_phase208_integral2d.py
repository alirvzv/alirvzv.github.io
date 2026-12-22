"""Phase 208: adaptive 2-D integration and tensor Gauss-Legendre.

The core already ships integral2/quad2d, so this phase adds the
non-colliding integral2d (with an error estimate) and gauss2d.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _scalar(v, what, fname):
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or a.size != 1 \
                or np.iscomplexobj(a):
            raise EvalError(f"{fname}: {what} باید اسکالر حقیقی باشد")
        x = float(np.asarray(a, dtype=float).ravel()[0])
        if not math.isfinite(x):
            raise EvalError(f"{fname}: {what} باید متناهی باشد")
        return x

    def _call(it, fun, args, fname):
        if isinstance(fun, str):
            out = it.call_named(fun, args, 1)
        else:
            try:
                out = it.call_handle(fun, args, 1)
            except AttributeError:
                raise EvalError(
                    f"{fname}: تابع دستگیرهٔ تابع (@f) یا نام تابع است"
                ) from None
        a = H["as_array"](out)
        if not isinstance(a, np.ndarray) or a.size != 1:
            raise EvalError(f"{fname}: تابع باید اسکالر برگرداند")
        return a.ravel()[0]

    def _parse(it, a, fname, extra):
        if len(a) < 5:
            raise EvalError(
                f"{fname} پنج ورودی می‌خواهد: "
                f"q = {fname}(@(x, y) x.*y, xmin, xmax, ymin, ymax)")
        fun = a[0]
        xmin = _scalar(a[1], "xmin", fname)
        xmax = _scalar(a[2], "xmax", fname)

        def limit(v, what):
            is_handle = hasattr(v, "params") and hasattr(v, "body")
            if isinstance(v, str) or is_handle:
                def of_x(x, _v=v):
                    val = _call(it, _v, [np.array([[x]])], fname)
                    if isinstance(val, complex) \
                            or not math.isfinite(float(val)):
                        raise EvalError(
                            f"{fname}: {what} باید متناهی و حقیقی باشد")
                    return float(val)
                return of_x
            c = _scalar(v, what, fname)
            return lambda x, _c=c: _c

        ymin = limit(a[3], "ymin")
        ymax = limit(a[4], "ymax")
        rest = a[5:]
        if len(rest) > extra:
            raise EvalError(f"{fname}: ورودی اضافی داده شد")
        return fun, xmin, xmax, ymin, ymax, rest

    def _integrand(it, fun, ymin, ymax, fname, counter):
        """g(x, t) on the unit square via y = ymin + (ymax-ymin) t."""
        def g(x, t):
            lo, hi = ymin(x), ymax(x)
            y = lo + (hi - lo) * t
            counter[0] += 1
            if counter[0] > 200000:
                raise EvalError(
                    f"{fname}: شمار ارزیابی تابع از حد گذشت؛ "
                    "تلرانس را بزرگ‌تر کن")
            val = _call(it, fun, [np.array([[x]]), np.array([[y]])], fname)
            if isinstance(val, complex):
                if abs(val.imag) > 0:
                    raise EvalError(f"{fname}: تابع باید حقیقی باشد")
                val = val.real
            val = float(val)
            if not math.isfinite(val):
                raise EvalError(
                    f"{fname}: تابع در نقطه‌ای از ناحیه متناهی نیست")
            return val * (hi - lo)
        return g

    def integral2d(it, a):
        fname = "integral2d"
        fun, xmin, xmax, ymin, ymax, rest = _parse(it, a, fname, 4)
        opts = H["name_value"](fname, rest, ["AbsTol", "RelTol"])
        abstol = _scalar(opts["AbsTol"], "AbsTol", fname) \
            if "AbsTol" in opts else 1e-10
        reltol = _scalar(opts["RelTol"], "RelTol", fname) \
            if "RelTol" in opts else 1e-8
        if abstol < 0 or reltol < 0 or abstol + reltol == 0:
            raise EvalError(
                "integral2d: AbsTol و RelTol نامنفی و دست‌کم یکی مثبت است")
        if xmin == xmax:
            return H["multi_out"](it, [np.array([[0.0]]),
                                       np.array([[0.0]])])
        sign = 1.0
        if xmax < xmin:
            xmin, xmax, sign = xmax, xmin, -1.0
        counter = [0]
        g = _integrand(it, fun, ymin, ymax, fname, counter)
        cache = {}

        def gv(x, t):
            key = (x, t)
            if key not in cache:
                cache[key] = g(x, t)
            return cache[key]

        def simpson(x0, x1, t0, t1):
            xm, tm = (x0 + x1) / 2, (t0 + t1) / 2
            wx = (1.0, 4.0, 1.0)
            total = 0.0
            for i, x in enumerate((x0, xm, x1)):
                for j, t in enumerate((t0, tm, t1)):
                    total += wx[i] * wx[j] * gv(x, t)
            return total * (x1 - x0) * (t1 - t0) / 36.0

        def adapt(x0, x1, t0, t1, whole, tol, depth):
            xm, tm = (x0 + x1) / 2, (t0 + t1) / 2
            parts = [simpson(x0, xm, t0, tm), simpson(xm, x1, t0, tm),
                     simpson(x0, xm, tm, t1), simpson(xm, x1, tm, t1)]
            refined = sum(parts)
            err = abs(refined - whole) / 15.0
            if depth <= 0 or err <= tol:
                return refined + (refined - whole) / 15.0, err
            quads = [(x0, xm, t0, tm), (xm, x1, t0, tm),
                     (x0, xm, tm, t1), (xm, x1, tm, t1)]
            value, total_err = 0.0, 0.0
            for (qx0, qx1, qt0, qt1), part in zip(quads, parts):
                v, e = adapt(qx0, qx1, qt0, qt1, part, tol / 4, depth - 1)
                value += v
                total_err += e
            return value, total_err

        whole = simpson(xmin, xmax, 0.0, 1.0)
        tol = abstol + reltol * abs(whole)
        value, err = adapt(xmin, xmax, 0.0, 1.0, whole, tol, 14)
        return H["multi_out"](it, [
            np.array([[sign * value]]), np.array([[err]])])

    def gauss2d(it, a):
        fname = "gauss2d"
        fun, xmin, xmax, ymin, ymax, rest = _parse(it, a, fname, 1)
        n = 5
        if rest:
            nf = _scalar(rest[0], "n", fname)
            if nf != int(nf) or not 1 <= nf <= 100:
                raise EvalError("gauss2d: n شمار گره در هر بعد، 1 تا 100 است")
            n = int(nf)
        counter = [0]
        g = _integrand(it, fun, ymin, ymax, fname, counter)
        nodes, weights = np.polynomial.legendre.leggauss(n)
        xs = (xmin + xmax) / 2 + (xmax - xmin) / 2 * nodes
        ts = 0.5 + 0.5 * nodes
        total = 0.0
        for i in range(n):
            for j in range(n):
                total += weights[i] * weights[j] * g(xs[i], ts[j])
        return np.array([[total * (xmax - xmin) / 4.0]])

    cat = "حساب عددی"
    return {
        "integral2d": (integral2d,
                       "[q, err] = integral2d(fun, xmin, xmax, ymin, ymax)\n"
                       "انتگرال دوبعدی تطبیقی سیمپسون با برآورد خطا؛ ymin و ymax "
                       "می‌توانند دستگیرهٔ تابعی از x باشند (ناحیهٔ غیرمستطیلی) و "
                       "گزینه‌های 'AbsTol' و 'RelTol' تلرانس را تنظیم می‌کنند. "
                       "حدود باید متناهی باشند.\n"
                       "مثال: [q, err] = integral2d(@(x, y) x.*y, 0, 1, 0, 1);",
                       (-1, 2), cat),
        "gauss2d": (gauss2d,
                    "q = gauss2d(fun, xmin, xmax, ymin, ymax, n)\n"
                    "انتگرال دوبعدی با قاعدهٔ گاوس-لژاندر تانسوری n گره در هر بعد "
                    "(پیش‌فرض 5)؛ برای چندجمله‌ای تا درجهٔ 2n-1 در هر متغیر دقیق "
                    "است و ymin/ymax می‌توانند تابع x باشند.\n"
                    "مثال: q = gauss2d(@(x, y) x.^2 + y.^2, 0, 1, 0, 1, 3);",
                    (-1, 1), cat),
    }
