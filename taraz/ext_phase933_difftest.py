"""Phase 933: differential testing framework (difftest).

difftest(f, g, lo, hi, ...) feeds the same generated inputs
(boundary points, then seeded uniform samples, every fourth
snapped to integers) to two implementations and compares their
numeric outputs elementwise under |f-g| <= Tol*(1+|g|).  NaN
agrees with NaN and same-signed Inf with itself; one side
throwing while the other returns is a mismatch, both throwing
is agreement.  All N inputs run (mismatch count and worst
difference are reported), and the first mismatching input is
shrunk toward the simplest point of the box, keeping the
mismatch, so the witness sits on the divergence boundary.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    ERRORS = (EvalError, IndexError, ZeroDivisionError,
              OverflowError, ValueError, TypeError, KeyError)

    def num(x):
        return np.array([[float(x)]])

    def bounds(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"difftest: {name} بردار عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"difftest: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(f"difftest: {name} بردار ناتهی است")
        arr = arr.ravel()
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"difftest: {name} متناهی است")
        return arr

    def opt_int(opts, key, default, lo, hi):
        if key not in opts:
            return default
        arr = H["as_array"](opts[key])
        if np.iscomplexobj(arr) or arr.size != 1:
            raise EvalError(f"difftest: {key} عدد صحیح است")
        v = float(arr.ravel()[0])
        if v != int(v) or not lo <= v <= hi:
            raise EvalError(
                f"difftest: {key} عدد صحیح میان {lo} و {hi} است")
        return int(v)

    def difftest(it, a):
        if len(a) < 4:
            raise EvalError(
                "difftest چهار ورودی می‌خواهد: [ok, info] = "
                "difftest(f, g, lo, hi, 'N', n, 'Seed', s, "
                "'Tol', t)")
        f, g = a[0], a[1]
        for name, fn in (("f", f), ("g", g)):
            if not isinstance(fn, str) and not (
                    hasattr(fn, "params") or hasattr(fn, "name")):
                raise EvalError(
                    f"difftest: {name} دستگیرهٔ تابع (@f) یا نام "
                    "تابع است")
        lo = bounds(a[2], "lo")
        hi = bounds(a[3], "hi")
        if lo.size == 1 and hi.size > 1:
            lo = np.full(hi.size, lo[0])
        if hi.size == 1 and lo.size > 1:
            hi = np.full(lo.size, hi[0])
        if lo.size != hi.size:
            raise EvalError(
                "difftest: lo و hi هم‌بُعدند (اسکالر پخش می‌شود)")
        if np.any(lo > hi):
            raise EvalError("difftest: هر lo از hi خودش بزرگ‌تر نیست")
        dim = lo.size
        if dim > 100:
            raise EvalError("difftest: بُعد ورودی بیش از اندازه است")
        opts = H["name_value"](
            "difftest", list(a[4:]),
            ["N", "Seed", "Tol", "Shrink"]) if len(a) > 4 else {}
        n = opt_int(opts, "N", 200, 1, 100000)
        seed = opt_int(opts, "Seed", 1, 0, 2 ** 31 - 1)
        shrink_on = opt_int(opts, "Shrink", 1, 0, 1)
        tol = 1e-9
        if "Tol" in opts:
            arr = H["as_array"](opts["Tol"])
            if np.iscomplexobj(arr) or arr.size != 1:
                raise EvalError("difftest: Tol عدد نامنفی است")
            tol = float(arr.ravel()[0])
            if not np.isfinite(tol) or tol < 0:
                raise EvalError("difftest: Tol عدد نامنفی است")
        target = np.clip(np.zeros(dim), lo, hi)

        def evaluate(fn, x):
            """Output vector, or None when fn throws."""
            try:
                if isinstance(fn, str):
                    out = it.call_named(
                        fn, [x.reshape(1, -1)], 1)
                else:
                    out = it.call_handle(
                        fn, [x.reshape(1, -1)], 1)
            except ERRORS:
                return None
            if H["text_of"](out) is not None:
                raise EvalError(
                    "difftest: خروجی f و g بردار عددی است")
            arr = H["as_array"](out)
            if np.iscomplexobj(arr):
                if np.any(arr.imag != 0):
                    raise EvalError(
                        "difftest: خروجی f و g مختلط نیست")
                arr = arr.real
            arr = np.asarray(arr, dtype=float)
            if arr.ndim != 2 or arr.size == 0:
                raise EvalError(
                    "difftest: خروجی f و g بردار عددی ناتهی است")
            return arr.ravel()

        def compare(x):
            """(mismatch, max scaled diff, f out, g out)."""
            fo = evaluate(f, x)
            go = evaluate(g, x)
            if fo is None and go is None:
                return False, 0.0, fo, go
            if fo is None or go is None:
                return True, np.inf, fo, go
            if fo.size != go.size:
                return True, np.inf, fo, go
            with np.errstate(invalid="ignore"):
                diff = np.abs(fo - go)
                scaled = diff / (1.0 + np.abs(go))
            both_nan = np.isnan(fo) & np.isnan(go)
            same_inf = np.isinf(fo) & (fo == go)
            scaled = np.where(both_nan | same_inf, 0.0, scaled)
            worst = float(np.max(scaled)) if scaled.size else 0.0
            return bool(worst > tol), worst, fo, go

        rng = np.random.default_rng(seed)
        drawn = []
        seen = set()
        for c in (lo, hi, (lo + hi) / 2, target):
            key = tuple(float(v) for v in c)
            if key not in seen:
                seen.add(key)
                drawn.append(np.array(c, dtype=float))
        k = 0
        while len(drawn) < n:
            x = lo + rng.random(dim) * (hi - lo)
            k += 1
            if k % 4 == 0:
                x = np.clip(np.round(x), lo, hi)
            drawn.append(x)
        drawn = drawn[:n]

        n_mismatch = 0
        n_error_mismatch = 0
        max_diff = 0.0
        first = None
        for x in drawn:
            mismatch, worst, fo, go = compare(x)
            if np.isfinite(worst):
                max_diff = max(max_diff, worst)
            if mismatch:
                n_mismatch += 1
                if fo is None or go is None:
                    n_error_mismatch += 1
                if first is None:
                    first = x.copy()

        shrunk = np.zeros((1, 0))
        shrink_steps = 0
        f_out = np.zeros((1, 0))
        g_out = np.zeros((1, 0))
        if first is not None:
            cur = first.copy()
            if shrink_on:
                budget = [5000]

                def still_mismatch(x):
                    if budget[0] <= 0:
                        return False
                    budget[0] -= 1
                    return compare(x)[0]

                for _round in range(50):
                    improved = False
                    for i in range(dim):
                        if cur[i] == target[i]:
                            continue
                        cand = cur.copy()
                        cand[i] = target[i]
                        if still_mismatch(cand):
                            cur = cand
                            shrink_steps += 1
                            improved = True
                            continue
                        good, bad = target[i], cur[i]
                        for _ in range(60):
                            mid = (good + bad) / 2
                            if mid == good or mid == bad:
                                break
                            cand = cur.copy()
                            cand[i] = mid
                            if still_mismatch(cand):
                                bad = mid
                            else:
                                good = mid
                        if bad != cur[i]:
                            cur = cur.copy()
                            cur[i] = bad
                            shrink_steps += 1
                            improved = True
                    if not improved:
                        break
            shrunk = cur.reshape(1, -1)
            _, _, fo, go = compare(cur)
            if fo is not None:
                f_out = fo.reshape(1, -1)
            if go is not None:
                g_out = go.reshape(1, -1)

        ok = n_mismatch == 0
        fields = ["passed", "nRun", "nMismatch", "nErrorMismatch",
                  "maxDiff", "tol", "counterexample", "shrunk",
                  "fOut", "gOut", "shrinkSteps", "seed", "dim"]
        row = {
            "passed": num(1 if ok else 0),
            "nRun": num(len(drawn)),
            "nMismatch": num(n_mismatch),
            "nErrorMismatch": num(n_error_mismatch),
            "maxDiff": num(max_diff),
            "tol": num(tol),
            "counterexample": (first.reshape(1, -1)
                               if first is not None
                               else np.zeros((1, 0))),
            "shrunk": shrunk,
            "fOut": f_out,
            "gOut": g_out,
            "shrinkSteps": num(shrink_steps),
            "seed": num(seed),
            "dim": num(dim),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [H["logical_scalar"](ok), info])

    help_text = (
        "[ok, info] = difftest(f, g, lo, hi, 'N', n, 'Seed', s, "
        "'Tol', t, 'Shrink', 1)\n"
        "آزمون تفاضلی دو پیاده‌سازی: ورودی‌های یکسان ــ نخست نقاط "
        "مرزی جعبهٔ [lo, hi]، سپس نمونه‌های یکنواخت با بذر Seed که هر "
        "چهارمی به عدد صحیح گرد می‌شود ــ به f و g داده و خروجی‌های "
        "عددی عنصر‌به‌عنصر با معیار |f-g| <= Tol*(1+|g|) سنجیده "
        "می‌شوند. NaN با NaN و بی‌نهایت هم‌علامت با خودش توافق است؛ "
        "خطای یک سو و بازگشت سوی دیگر ناسازگاری است و خطای هر دو "
        "توافق. هر N ورودی اجرا می‌شود تا شمار ناسازگاری و بدترین "
        "اختلاف مقیاس‌شده گزارش شود و نخستین ورودی ناسازگار به سوی "
        "ساده‌ترین نقطهٔ جعبه کوچک‌سازی می‌شود چنان‌که ناسازگاری "
        "بماند، پس شاهد روی مرز واگرایی می‌نشیند. info مثال نقض، "
        "صورت کوچک‌شده و خروجی هر دو سو در آن نقطه را دارد.\n"
        "مثال: [ok, info] = difftest(@(x) x(1)^2, @(x) x(1)*x(1), "
        "-5, 5, 'Seed', 1)")
    return {"difftest": (difftest, help_text, (-1, 2),
                         "آزمون و راستی‌آزمایی")}
