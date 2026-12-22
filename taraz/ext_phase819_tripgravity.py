"""Phase 819: doubly constrained gravity model of trip
distribution, balanced by iterative proportional fitting
(Furness): T_ij = a_i*b_j*P_i*A_j*F_ij with row sums P and column
sums A (attractions rescaled to the production total first).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def vec(name, v):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                f"tripgravity: {name} باید عددی باشد") from None
        if a.size == 0 or min(a.shape) != 1:
            raise EvalError(f"tripgravity: {name} بردار ناتهی است")
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"tripgravity: {name} مقدار نامتناهی دارد")
        return a.ravel()

    def tripgravity(it, a):
        if len(a) != 3:
            raise EvalError(
                "tripgravity سه ورودی می‌خواهد: "
                "[T, info] = tripgravity(P, A, F)")
        prod = vec("P", a[0])
        attr = vec("A", a[1])
        try:
            fric = np.asarray(H["as_array"](a[2]), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError("tripgravity: F باید عددی باشد") \
                from None
        if fric.ndim != 2 or fric.shape != (prod.size, attr.size):
            raise EvalError(
                "tripgravity: F ماتریس اصطکاک با سطر به شمار "
                "مبدأها و ستون به شمار مقصدهاست")
        if not np.all(np.isfinite(fric)):
            raise EvalError("tripgravity: F مقدار نامتناهی دارد")
        if np.any(prod < 0) or np.any(attr < 0) \
                or np.any(fric < 0):
            raise EvalError(
                "tripgravity: تولید، جذب و اصطکاک نامنفی‌اند")
        total_p = float(np.sum(prod))
        total_a = float(np.sum(attr))
        if total_p <= 0 or total_a <= 0:
            raise EvalError(
                "tripgravity: مجموع تولید و مجموع جذب هر دو "
                "مثبت‌اند")
        # A zone that must send/receive trips needs a reachable
        # partner with positive friction.
        for i in range(prod.size):
            if prod[i] > 0 and not np.any(
                    (fric[i] > 0) & (attr > 0)):
                raise EvalError(
                    f"tripgravity: مبدأ {i + 1} هیچ مقصد "
                    "دسترس‌پذیری با اصطکاک مثبت ندارد")
        for j in range(attr.size):
            if attr[j] > 0 and not np.any(
                    (fric[:, j] > 0) & (prod > 0)):
                raise EvalError(
                    f"tripgravity: مقصد {j + 1} از هیچ مبدأیی "
                    "دسترس‌پذیر نیست")
        attr_scaled = attr * (total_p / total_a)
        trips = np.outer(prod, attr_scaled) * fric
        tol = 1e-10 * max(total_p, 1.0)
        iterations = 0
        for iterations in range(1, 10001):
            row = np.sum(trips, axis=1)
            scale = np.where(row > 0, prod / np.maximum(row, 1e-300),
                             0.0)
            scale = np.where(prod > 0, scale, 0.0)
            trips = trips * scale[:, None]
            col = np.sum(trips, axis=0)
            scale = np.where(
                col > 0, attr_scaled / np.maximum(col, 1e-300), 0.0)
            scale = np.where(attr_scaled > 0, scale, 0.0)
            trips = trips * scale[None, :]
            err = max(
                float(np.max(np.abs(np.sum(trips, axis=1) - prod))),
                float(np.max(
                    np.abs(np.sum(trips, axis=0) - attr_scaled))))
            if err <= tol:
                break
        else:
            raise EvalError(
                "tripgravity: برازش تناسبی تکراری در ۱۰۰۰۰ دور "
                "همگرا نشد؛ الگوی صفرهای F را بررسی کن")
        fields = ["iterations", "rowError", "colError",
                  "totalTrips", "attractionScale"]
        row = {
            "iterations": np.array([[float(iterations)]]),
            "rowError": np.array([[float(np.max(
                np.abs(np.sum(trips, axis=1) - prod)))]]),
            "colError": np.array([[float(np.max(
                np.abs(np.sum(trips, axis=0) - attr_scaled)))]]),
            "totalTrips": np.array([[float(np.sum(trips))]]),
            "attractionScale": np.array([[total_p / total_a]]),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [trips, info])

    help_text = (
        "[T, info] = tripgravity(P, A, F)\n"
        "مدل جاذبهٔ دوسویه‌مقید توزیع سفر: P(i) سفرهای تولیدی "
        "ناحیهٔ i، A(j) سفرهای جذبی ناحیهٔ j و F(i,j) عامل "
        "اصطکاک یا بازدارندگی میان آن‌هاست (مثلاً exp(-beta*c) با "
        "هزینهٔ c). ماتریس سفر T با برازش تناسبی تکراری "
        "(فورنس) چنان متوازن می‌شود که مجموع سطرهایش P و مجموع "
        "ستون‌هایش A باشد؛ اگر مجموع A با مجموع P برابر نباشد، "
        "A نخست به مجموع P مقیاس می‌شود و ضریب مقیاس در info "
        "می‌آید. صفر در F یعنی آن جفت مبدأ–مقصد ممنوع است و "
        "همان صفر در T می‌ماند. info شمار دورها و خطای سطر و "
        "ستون را می‌دهد.\n"
        "مثال: [T, info] = tripgravity([100 200], [150 150], "
        "[2 1; 1 2])")
    return {"tripgravity": (tripgravity, help_text, (3, 2),
                            "جعبه‌ابزار مهندسی صنایع")}
