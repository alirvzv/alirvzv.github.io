"""Phase 939: design-by-contract verification (contractcheck).

contractcheck(f, pre, post, lo, hi, ...) checks a contract over
generated inputs from the box [lo, hi] (boundary points, then
seeded uniform samples): inputs violating the precondition
pre(x) are skipped, the rest must satisfy the postcondition
post(x, f(x)) and, when given, the invariant inv(x) on the
input and inv(f(x)) on the output.  A violating input is shrunk
toward the simplest point of the box while the precondition
still holds and the contract still breaks.  If no sampled input
satisfies the precondition the contract is vacuous -- reported
as such with ok false, never as a pass.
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
            raise EvalError(
                f"contractcheck: {name} بردار عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(
                    f"contractcheck: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(
                f"contractcheck: {name} بردار ناتهی است")
        arr = arr.ravel()
        if not np.all(np.isfinite(arr)):
            raise EvalError(
                f"contractcheck: {name} متناهی است")
        return arr

    def opt_int(opts, key, default, lo, hi):
        if key not in opts:
            return default
        arr = H["as_array"](opts[key])
        if np.iscomplexobj(arr) or arr.size != 1:
            raise EvalError(
                f"contractcheck: {key} عدد صحیح است")
        v = float(arr.ravel()[0])
        if v != int(v) or not lo <= v <= hi:
            raise EvalError(
                f"contractcheck: {key} عدد صحیح میان {lo} و "
                f"{hi} است")
        return int(v)

    def contractcheck(it, a):
        if len(a) < 5:
            raise EvalError(
                "contractcheck پنج ورودی می‌خواهد: [ok, info] = "
                "contractcheck(f, pre, post, lo, hi, 'N', n, "
                "'Seed', s, 'Invariant', inv)")
        f, pre, post = a[0], a[1], a[2]
        for name, fn in (("f", f), ("pre", pre), ("post", post)):
            if not isinstance(fn, str) and not (
                    hasattr(fn, "params") or hasattr(fn, "name")):
                raise EvalError(
                    f"contractcheck: {name} دستگیرهٔ تابع (@f) "
                    "یا نام تابع است")
        lo = bounds(a[3], "lo")
        hi = bounds(a[4], "hi")
        if lo.size == 1 and hi.size > 1:
            lo = np.full(hi.size, lo[0])
        if hi.size == 1 and lo.size > 1:
            hi = np.full(lo.size, hi[0])
        if lo.size != hi.size:
            raise EvalError(
                "contractcheck: lo و hi هم‌بُعدند (اسکالر پخش "
                "می‌شود)")
        if np.any(lo > hi):
            raise EvalError(
                "contractcheck: هر lo از hi خودش بزرگ‌تر نیست")
        dim = lo.size
        if dim > 100:
            raise EvalError(
                "contractcheck: بُعد ورودی بیش از اندازه است")
        opts = H["name_value"](
            "contractcheck", list(a[5:]),
            ["N", "Seed", "Shrink", "Invariant"]) \
            if len(a) > 5 else {}
        n = opt_int(opts, "N", 200, 1, 100000)
        seed = opt_int(opts, "Seed", 1, 0, 2 ** 31 - 1)
        shrink_on = opt_int(opts, "Shrink", 1, 0, 1)
        inv = opts.get("Invariant")
        if inv is not None and not isinstance(inv, str) \
                and not (hasattr(inv, "params")
                         or hasattr(inv, "name")):
            raise EvalError(
                "contractcheck: Invariant دستگیرهٔ تابع است")
        target = np.clip(np.zeros(dim), lo, hi)

        def call(fn, args):
            if isinstance(fn, str):
                return it.call_named(fn, args, 1)
            return it.call_handle(fn, args, 1)

        def truthy(fn, args, what):
            """Logical answer; an error inside counts as false,
            a non-scalar answer is a usage error."""
            try:
                out = call(fn, args)
            except ERRORS:
                return False
            if H["text_of"](out) is not None:
                raise EvalError(
                    f"contractcheck: {what} مقدار منطقی اسکالر "
                    "می‌دهد")
            arr = H["as_array"](out)
            if np.iscomplexobj(arr) or arr.size != 1:
                raise EvalError(
                    f"contractcheck: {what} مقدار منطقی اسکالر "
                    "می‌دهد")
            return bool(arr.ravel()[0] != 0)

        def check(x):
            """(status, y): status in 'skip' (precondition or
            input invariant false), 'ok', 'post' (postcondition
            false), 'invariant' (output invariant false),
            'error' (f threw)."""
            x_row = x.reshape(1, -1)
            if not truthy(pre, [x_row], "pre"):
                return "skip", None
            if inv is not None and not truthy(
                    inv, [x_row], "Invariant"):
                return "skip", None
            try:
                y = call(f, [x_row])
            except ERRORS:
                return "error", None
            if not truthy(post, [x_row, y], "post"):
                return "post", y
            if inv is not None and not truthy(
                    inv, [y], "Invariant"):
                return "invariant", y
            return "ok", y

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

        n_checked = n_skipped = 0
        first = None
        first_kind = ""
        for x in drawn:
            status, _ = check(x)
            if status == "skip":
                n_skipped += 1
                continue
            n_checked += 1
            if status != "ok" and first is None:
                first = x.copy()
                first_kind = status

        vacuous = n_checked == 0
        shrunk = np.zeros((1, 0))
        shrink_steps = 0
        y_out = np.zeros((1, 0))
        if first is not None:
            cur = first.copy()
            if shrink_on:
                budget = [5000]

                def still_breaks(x):
                    if budget[0] <= 0:
                        return False
                    budget[0] -= 1
                    return check(x)[0] not in ("ok", "skip")

                for _round in range(50):
                    improved = False
                    for i in range(dim):
                        if cur[i] == target[i]:
                            continue
                        cand = cur.copy()
                        cand[i] = target[i]
                        if still_breaks(cand):
                            cur = cand
                            shrink_steps += 1
                            improved = True
                            continue
                        # Bisect: target side does not break the
                        # contract (ok or skipped), cur breaks it.
                        good, bad = target[i], cur[i]
                        for _ in range(60):
                            mid = (good + bad) / 2
                            if mid == good or mid == bad:
                                break
                            cand = cur.copy()
                            cand[i] = mid
                            if still_breaks(cand):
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
            status, y = check(cur)
            first_kind = status
            if y is not None and H["text_of"](y) is None:
                arr = H["as_array"](y)
                if not np.iscomplexobj(arr) and arr.ndim == 2:
                    y_out = np.asarray(arr, dtype=float)

        ok = first is None and not vacuous
        fields = ["passed", "vacuous", "nSampled", "nChecked",
                  "nSkippedPre", "violationKind",
                  "counterexample", "shrunk", "yOut",
                  "shrinkSteps", "seed", "dim"]
        row = {
            "passed": num(1 if ok else 0),
            "vacuous": num(1 if vacuous else 0),
            "nSampled": num(len(drawn)),
            "nChecked": num(n_checked),
            "nSkippedPre": num(n_skipped),
            "violationKind": first_kind,
            "counterexample": (first.reshape(1, -1)
                               if first is not None
                               else np.zeros((1, 0))),
            "shrunk": shrunk,
            "yOut": y_out,
            "shrinkSteps": num(shrink_steps),
            "seed": num(seed),
            "dim": num(dim),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [H["logical_scalar"](ok), info])

    help_text = (
        "[ok, info] = contractcheck(f, pre, post, lo, hi, 'N', n, "
        "'Seed', s, 'Invariant', inv, 'Shrink', 1)\n"
        "وارسی قرارداد طراحی: ورودی‌ها از جعبهٔ [lo, hi] ساخته "
        "می‌شوند ــ نخست نقاط مرزی، سپس نمونه‌های یکنواخت با بذر "
        "Seed ــ ورودی ناقض پیش‌شرط pre(x) کنار گذاشته می‌شود و "
        "بقیه باید پس‌شرط post(x, f(x)) و در صورت دادن Invariant، "
        "ناوردا روی ورودی و خروجی را نگه دارند. ورودی ناقض به سوی "
        "ساده‌ترین نقطهٔ جعبه کوچک‌سازی می‌شود چنان‌که پیش‌شرط "
        "بماند و قرارداد همچنان بشکند. اگر هیچ نمونه‌ای پیش‌شرط را "
        "ارضا نکند قرارداد تهی (vacuous) گزارش می‌شود و ok نادرست "
        "است، هرگز گذر شمرده نمی‌شود. info شمار نمونه و وارسی و "
        "کنارگذاشته، گونهٔ نقض، مثال نقض و صورت کوچک‌شده و خروجی "
        "در آن نقطه را دارد.\n"
        "مثال: [ok, info] = contractcheck(@(x) sqrt(x(1)), "
        "@(x) x(1) >= 0, @(x, y) y >= 0 && "
        "abs(y^2 - x(1)) < 1e-9, 0, 100, 'Seed', 1)")
    return {"contractcheck": (contractcheck, help_text, (-1, 2),
                              "آزمون و راستی‌آزمایی")}
