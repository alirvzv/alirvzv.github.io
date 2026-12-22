"""Phase 931: property-based testing with shrinking (propcheck).

propcheck(prop, lo, hi, ...) draws inputs x (row vectors) from the
box [lo, hi] -- boundary points first (corners, centre, the point
nearest zero), then seeded uniform samples, every fourth snapped
to integers -- and checks the logical property prop(x).  The first
failing input is shrunk: each coordinate is pulled toward the
simplest value in its range (zero when reachable, else the nearer
bound) by candidate replacement and bisection, keeping the
property false throughout, so the reported counterexample sits on
the failure boundary instead of being a random large witness.
An EvalError inside prop counts as a failure of that input.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def call(it, f, args):
        if isinstance(f, str):
            return it.call_named(f, args, 1)
        if hasattr(f, "params") or hasattr(f, "name"):
            return it.call_handle(f, args, 1)
        raise EvalError(
            "propcheck: prop دستگیرهٔ تابع (@f) یا نام تابع است؛ "
            "مثل propcheck(@(x) x(1) >= 0, -10, 10)")

    def bounds(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"propcheck: {name} بردار عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"propcheck: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(f"propcheck: {name} بردار ناتهی است")
        arr = arr.ravel()
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"propcheck: {name} متناهی است")
        return arr

    def opt_int(opts, key, default, lo, hi):
        if key not in opts:
            return default
        arr = H["as_array"](opts[key])
        if np.iscomplexobj(arr) or arr.size != 1:
            raise EvalError(f"propcheck: {key} عدد صحیح است")
        v = float(arr.ravel()[0])
        if v != int(v) or not lo <= v <= hi:
            raise EvalError(
                f"propcheck: {key} عدد صحیح میان {lo} و {hi} است")
        return int(v)

    def propcheck(it, a):
        if len(a) < 3:
            raise EvalError(
                "propcheck سه ورودی می‌خواهد: [ok, info] = "
                "propcheck(prop, lo, hi, 'N', n, 'Seed', s)")
        prop = a[0]
        if not isinstance(prop, str) and not (
                hasattr(prop, "params") or hasattr(prop, "name")):
            raise EvalError(
                "propcheck: prop دستگیرهٔ تابع (@f) یا نام تابع "
                "است؛ مثل propcheck(@(x) x(1) >= 0, -10, 10)")
        lo = bounds(a[1], "lo")
        hi = bounds(a[2], "hi")
        if lo.size == 1 and hi.size > 1:
            lo = np.full(hi.size, lo[0])
        if hi.size == 1 and lo.size > 1:
            hi = np.full(lo.size, hi[0])
        if lo.size != hi.size:
            raise EvalError(
                "propcheck: lo و hi هم‌بُعدند (اسکالر پخش می‌شود)")
        if np.any(lo > hi):
            raise EvalError("propcheck: هر lo از hi خودش بزرگ‌تر نیست")
        dim = lo.size
        if dim > 100:
            raise EvalError("propcheck: بُعد ورودی بیش از اندازه است")
        opts = H["name_value"](
            "propcheck", list(a[3:]), ["N", "Seed", "Shrink"]) \
            if len(a) > 3 else {}
        n = opt_int(opts, "N", 200, 1, 100000)
        seed = opt_int(opts, "Seed", 1, 0, 2 ** 31 - 1)
        shrink_on = opt_int(opts, "Shrink", 1, 0, 1)
        target = np.clip(np.zeros(dim), lo, hi)

        def holds(x):
            """True/False for prop(x); EvalError counts as False,
            a non-scalar answer is a usage error, raised."""
            try:
                out = call(it, prop, [x.reshape(1, -1)])
            except (EvalError, IndexError, ZeroDivisionError,
                    OverflowError, ValueError, TypeError, KeyError):
                # Errors inside a handle can surface unwrapped
                # (a raw IndexError for x(2) on a 1-D input);
                # every one of them is a failure of this input.
                return False
            if H["text_of"](out) is not None:
                raise EvalError(
                    "propcheck: prop برای هر x یک مقدار منطقی "
                    "اسکالر می‌دهد")
            arr = H["as_array"](out)
            if np.iscomplexobj(arr) or arr.size != 1:
                raise EvalError(
                    "propcheck: prop برای هر x یک مقدار منطقی "
                    "اسکالر می‌دهد")
            return bool(arr.ravel()[0] != 0)

        rng = np.random.default_rng(seed)
        # Distinct boundary points once, in order; random cases
        # follow until N inputs are drawn.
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

        failing = None
        fail_index = 0
        n_run = 0
        for i, x in enumerate(drawn):
            n_run = i + 1
            if not holds(x):
                failing = x.copy()
                fail_index = i + 1
                break

        shrunk = np.zeros((1, 0))
        shrink_steps = 0
        if failing is not None and shrink_on:
            cur = failing.copy()
            budget = [5000]

            def still_fails(x):
                if budget[0] <= 0:
                    return False
                budget[0] -= 1
                return not holds(x)

            for _round in range(50):
                improved = False
                for i in range(dim):
                    if cur[i] == target[i]:
                        continue
                    cand = cur.copy()
                    cand[i] = target[i]
                    if still_fails(cand):
                        cur = cand
                        shrink_steps += 1
                        improved = True
                        continue
                    # Bisect between target (holds) and cur (fails)
                    # to sit on the failure boundary.
                    good, bad = target[i], cur[i]
                    for _ in range(60):
                        mid = (good + bad) / 2
                        if mid == good or mid == bad:
                            break
                        cand = cur.copy()
                        cand[i] = mid
                        if still_fails(cand):
                            bad = mid
                        else:
                            good = mid
                    if bad != cur[i]:
                        cur = cur.copy()
                        cur[i] = bad
                        shrink_steps += 1
                        improved = True
                    # Integer snap toward the target, when the
                    # snapped point still fails.
                    snap = np.floor(cur[i]) if cur[i] > target[i] \
                        else np.ceil(cur[i])
                    if snap != cur[i] and lo[i] <= snap <= hi[i]:
                        cand = cur.copy()
                        cand[i] = snap
                        if still_fails(cand):
                            cur = cand
                            shrink_steps += 1
                            improved = True
                if not improved:
                    break
            shrunk = cur.reshape(1, -1)
        elif failing is not None:
            shrunk = failing.reshape(1, -1)

        ok = failing is None
        fields = ["passed", "nRun", "nRequested", "failIndex",
                  "counterexample", "shrunk", "shrinkSteps",
                  "seed", "dim"]
        row = {
            "passed": num(1 if ok else 0),
            "nRun": num(n_run),
            "nRequested": num(n),
            "failIndex": num(fail_index),
            "counterexample": (failing.reshape(1, -1)
                               if failing is not None
                               else np.zeros((1, 0))),
            "shrunk": shrunk,
            "shrinkSteps": num(shrink_steps),
            "seed": num(seed),
            "dim": num(dim),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [H["logical_scalar"](ok), info])

    help_text = (
        "[ok, info] = propcheck(prop, lo, hi, 'N', n, 'Seed', s, "
        "'Shrink', 1)\n"
        "آزمون مبتنی بر ویژگی با کوچک‌ساز: ورودی‌های x (بردار سطری) "
        "از جعبهٔ [lo, hi] کشیده می‌شوند ــ نخست نقاط مرزی (گوشه‌ها، "
        "مرکز و نزدیک‌ترین نقطه به صفر)، سپس نمونه‌های یکنواخت با بذر "
        "Seed که هر چهارمی به عدد صحیح گرد می‌شود ــ و ویژگی منطقی "
        "prop(x) روی هر یک وارسی می‌شود. نخستین ورودی ناقض کوچک‌سازی "
        "می‌شود: هر مختصه با جایگزینی و دوبخشی به سوی ساده‌ترین مقدار "
        "بازه‌اش (صفر اگر دست‌یافتنی باشد) کشیده می‌شود چنان‌که ویژگی "
        "همچنان نادرست بماند، پس مثال نقض گزارش‌شده روی مرز شکست "
        "می‌نشیند نه شاهدی تصادفی و بزرگ. خطای درون prop شکست همان "
        "ورودی شمرده می‌شود. info شمار اجرا، اندیس شکست، مثال نقض و "
        "صورت کوچک‌شده‌اش را دارد؛ ok منطقی است.\n"
        "مثال: [ok, info] = propcheck(@(x) x(1)^2 >= 0, -10, 10, "
        "'N', 200, 'Seed', 1)")
    return {"propcheck": (propcheck, help_text, (-1, 2),
                          "آزمون و راستی‌آزمایی")}
