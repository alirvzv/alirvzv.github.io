"""Phase 845: lifetable -- period life table and life expectancy.

From deaths and mid-period population by age group: mx = D/N,
qx = w*mx/(1+(w/2)*mx) (ax = w/2), radix l0 = 100000,
Lx = w*(lx+lx+w)/2, and the final open interval has q=1 and
L = l/m.  ex = Tx/lx with Tx the reverse cumulative sum of Lx.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    import math

    def num(x):
        return np.array([[float(x)]])

    def vec(v, name):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"lifetable: {name} بردار عددی است") \
                from None
        if arr.size == 0 or min(arr.shape) != 1 \
                or not np.all(np.isfinite(arr)):
            raise EvalError(f"lifetable: {name} بردار ناتهی "
                            "متناهی است")
        return arr.ravel()

    def lifetable(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError("lifetable دو یا سه ورودی می‌خواهد: "
                            "[table, info] = lifetable(deaths, "
                            "population, ageWidth)")
        deaths = vec(a[0], "deaths")
        population = vec(a[1], "population")
        if len(deaths) != len(population):
            raise EvalError("lifetable: deaths و population "
                            "هم‌طول‌اند (یک عضو برای هر گروه سنی)")
        if len(deaths) < 2:
            raise EvalError("lifetable: دست‌کم 2 گروه سنی لازم "
                            "است و گروه پایانی باز است")
        if np.any(deaths < 0) or np.any(population <= 0):
            raise EvalError("lifetable: deaths نامنفی و population "
                            "جمعیت میانهٔ دوره و مثبت است")
        if len(a) == 3:
            try:
                width = np.asarray(H["as_array"](a[2]),
                                   dtype=float)
            except Exception:
                raise EvalError("lifetable: ageWidth عددی است") \
                    from None
            if width.size == 1:
                widths = np.full(len(deaths),
                                 float(width.ravel()[0]))
            elif min(width.shape) == 1 \
                    and width.size == len(deaths):
                widths = width.ravel()
            else:
                raise EvalError("lifetable: ageWidth یا اسکالر "
                                "است یا بردار هم‌طول گروه‌ها")
        else:
            widths = np.ones(len(deaths))
        if np.any(widths <= 0) or not np.all(np.isfinite(widths)):
            raise EvalError("lifetable: ageWidth پهنای گروه سنی "
                            "مثبت است")
        mx = deaths / population
        if mx[-1] <= 0:
            raise EvalError("lifetable: نرخ مرگ گروه پایانی باز "
                            "باید مثبت باشد تا امید زندگی تعریف "
                            "شود")
        n = len(deaths)
        qx = np.empty(n)
        for i in range(n - 1):
            w = widths[i]
            qx[i] = min(1.0, w * mx[i] / (1 + 0.5 * w * mx[i]))
        qx[-1] = 1.0
        lx = np.empty(n)
        lx[0] = 100000.0
        for i in range(1, n):
            lx[i] = lx[i - 1] * (1 - qx[i - 1])
        dx = lx * qx
        Lx = np.empty(n)
        for i in range(n - 1):
            Lx[i] = widths[i] * (lx[i] + lx[i + 1]) / 2
        Lx[-1] = lx[-1] / mx[-1]
        Tx = np.cumsum(Lx[::-1])[::-1]
        ex = Tx / lx
        ages = np.concatenate([[0.0], np.cumsum(widths)[:-1]])
        table = np.column_stack([ages, mx, qx, lx, dx, Lx, Tx,
                                 ex])
        # Median survival age: where lx crosses half the radix,
        # linear within the group.
        median_age = float("nan")
        for i in range(n):
            if lx[i] <= 50000:
                if i == 0:
                    median_age = 0.0
                else:
                    frac = (lx[i - 1] - 50000) / max(
                        lx[i - 1] - lx[i], 1e-12)
                    median_age = float(ages[i - 1]
                                       + frac * widths[i - 1])
                break
        if math.isnan(median_age):
            median_age = float(ages[-1] + ex[-1])
        fields = ["lifeExpectancy", "medianSurvival",
                  "infantMortality", "radix"]
        row = {
            "lifeExpectancy": num(ex[0]),
            "medianSurvival": num(median_age),
            "infantMortality": num(qx[0] * 1000),
            "radix": num(100000),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [table, info])

    return {
        "lifetable": (
            lifetable,
            "[table, info] = lifetable(deaths, population, "
            "ageWidth)\n"
            "جدول عمر دوره‌ای از مرگ‌ها و جمعیت میانهٔ دوره در هر "
            "گروه سنی با پهنای ageWidth (اسکالر یا بردار، پیش‌فرض "
            "۱ سال)؛ گروه پایانی باز است. table ستون‌های [سن آغاز "
            "گروه، mx نرخ مرگ، qx احتمال مرگ، lx بازماندگان از "
            "ریشهٔ 100000، dx مرگ‌ها، Lx نفر-سال، Tx و ex امید "
            "زندگی] را می‌دهد. info امید زندگی هنگام تولد، سن "
            "میانهٔ بقا و مرگ‌ومیر نوزادان در هر هزار تولد را "
            "می‌دهد.\n"
            "مثال: [table, info] = lifetable([50 5 8 30 120 400], "
            "[10000 40000 38000 30000 20000 8000], "
            "[1 4 15 20 20 1])",
            (-1, 2), "سلامت و اپیدمیولوژی"),
    }
