"""Phase 271: quadgk -- adaptive Gauss-Kronrod quadrature.

quad2d/integral already exist in the core, so this phase adds the
missing quadgk: QUADPACK adaptive Gauss-Kronrod (scipy.integrate.quad)
with an error estimate, infinite limits, waypoints for known
singularities/kinks, and complex-valued integrands (integrated as
separate real and imaginary parts).  The integrand is called with a
scalar, exactly as MATLAB quadgk calls it point by point.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _scalar(v, what):
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or a.size != 1 \
                or np.iscomplexobj(a):
            raise EvalError(f"quadgk: {what} باید اسکالر حقیقی باشد")
        return float(np.asarray(a, dtype=float).ravel()[0])

    def _call(it, fun, x, counter):
        counter[0] += 1
        if counter[0] > 200000:
            raise EvalError("quadgk: شمار ارزیابی تابع از حد گذشت؛ "
                            "تلرانس را بزرگ‌تر کن")
        if isinstance(fun, str):
            out = it.call_named(fun, [np.array([[x]])], 1)
        else:
            try:
                out = it.call_handle(fun, [np.array([[x]])], 1)
            except AttributeError:
                raise EvalError(
                    "quadgk: تابع دستگیرهٔ تابع (@f) یا نام تابع است"
                ) from None
        a = H["as_array"](out)
        if not isinstance(a, np.ndarray) or a.size != 1:
            raise EvalError("quadgk: تابع باید اسکالر برگرداند "
                            "(برای تابع برداری integral با "
                            "'ArrayValued' است)")
        return complex(np.asarray(a).ravel()[0])

    def quadgk(it, a):
        if len(a) < 3:
            raise EvalError(
                "quadgk دست‌کم سه ورودی می‌خواهد: "
                "[q, err] = quadgk(@(x) exp(-x.^2), 0, inf)")
        fun = a[0]
        lo = _scalar(a[1], "حد پایین")
        hi = _scalar(a[2], "حد بالا")
        if math.isnan(lo) or math.isnan(hi):
            raise EvalError("quadgk: حدود نباید NaN باشند")
        if lo == hi:
            return H["multi_out"](it, [np.array([[0.0]]),
                                       np.array([[0.0]])])
        opts = H["name_value"](
            "quadgk", a[3:],
            ["AbsTol", "RelTol", "Waypoints", "MaxIntervalCount"])
        abstol = _scalar(opts["AbsTol"], "AbsTol") \
            if "AbsTol" in opts else 1e-10
        reltol = _scalar(opts["RelTol"], "RelTol") \
            if "RelTol" in opts else 1e-6
        if abstol < 0 or reltol < 0 or abstol + reltol == 0 \
                or not (math.isfinite(abstol)
                        and math.isfinite(reltol)):
            raise EvalError(
                "quadgk: AbsTol و RelTol نامنفی و متناهی‌اند و "
                "دست‌کم یکی مثبت است")
        limit = 650
        if "MaxIntervalCount" in opts:
            lf = _scalar(opts["MaxIntervalCount"], "MaxIntervalCount")
            if lf != int(lf) or not 1 <= lf <= 100000:
                raise EvalError(
                    "quadgk: MaxIntervalCount عدد صحیح 1 تا 100000 است")
            limit = int(lf)
        points = None
        if "Waypoints" in opts:
            w = H["as_array"](opts["Waypoints"])
            if not isinstance(w, np.ndarray) or np.iscomplexobj(w):
                raise EvalError(
                    "quadgk: Waypoints بردار حقیقی نقاط میانی است")
            pts = np.asarray(w, dtype=float).ravel()
            if pts.size and (not np.all(np.isfinite(pts))
                             or np.any(pts <= min(lo, hi))
                             or np.any(pts >= max(lo, hi))):
                raise EvalError(
                    "quadgk: هر Waypoint باید متناهی و اکیداً میان "
                    "دو حد باشد")
            points = sorted(set(float(p) for p in pts)) or None
            if points and not (math.isfinite(lo)
                               and math.isfinite(hi)):
                raise EvalError(
                    "quadgk: Waypoints با حد نامتناهی نمی‌شود؛ "
                    "انتگرال را دستی بشکن")

        from scipy import integrate
        counter = [0]
        # Probe once so a bad handle fails before QUADPACK starts and
        # so complex-valued integrands are detected.
        probe_x = lo if math.isfinite(lo) else (
            hi - 1.0 if math.isfinite(hi) else 0.0)
        if math.isfinite(lo) and math.isfinite(hi):
            probe_x = 0.5 * (lo + hi)
        is_complex = _call(it, fun, probe_x, counter).imag != 0.0

        def part(which):
            def f(x):
                v = _call(it, fun, float(x), counter)
                return v.imag if which else v.real
            return f

        total, err_total = 0.0 + 0.0j, 0.0
        for which in ((0, 1) if is_complex else (0,)):
            try:
                val, err = integrate.quad(
                    part(which), lo, hi, epsabs=abstol,
                    epsrel=max(reltol, 5e-14), limit=limit,
                    points=points)
            except EvalError:
                raise
            except Exception as exc:
                raise EvalError(
                    f"quadgk: انتگرال‌گیری همگرا نشد ({exc})؛ "
                    "تلرانس را بزرگ‌تر یا Waypoints بده") from None
            if not (math.isfinite(val) and math.isfinite(err)):
                raise EvalError(
                    "quadgk: انتگرال متناهی نشد؛ تابع روی بازه "
                    "واگرا یا تکین است")
            total += val if which == 0 else 1j * val
            err_total = math.hypot(err_total, err)
        q = np.array([[total]]) if is_complex \
            else np.array([[total.real]])
        return H["multi_out"](it, [q, np.array([[err_total]])])

    return {"quadgk": (
        quadgk,
        "[q, err] = quadgk(fun, a, b, 'AbsTol', tol, 'RelTol', tol, "
        "'Waypoints', pts)\n"
        "انتگرال تطبیقی گاوس-کرونرود با برآورد خطا؛ حدود می‌توانند "
        "نامتناهی باشند، Waypoints نقاط تکین یا شکستگی معلوم را به "
        "زیربازه‌ها می‌شکند و تابع مختلط‌مقدار نیز پذیرفته است. "
        "پیش‌فرض AbsTol برابر 1e-10 و RelTol برابر 1e-6 است.\n"
        "مثال: [q, err] = quadgk(@(x) exp(-x.^2), 0, inf);",
        (-1, 2), "حساب عددی")}
