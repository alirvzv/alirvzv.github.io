"""Phase 535: depreciation schedules (depreciation).

Straight line, declining balance with switch to straight line,
sum-of-years-digits, units of production, and MACRS GDS (200%
declining balance, half-year convention, switch to straight line;
recovery periods 3, 5, 7, 10, 15, 20 years, salvage not deducted).
The MACRS generator reproduces the IRS percentage tables.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def scalar(v, name):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) \
                or arr.size != 1:
            raise EvalError(f"depreciation: {name} باید اسکالر عددی "
                            "حقیقی باشد")
        x = float(np.asarray(arr, dtype=float).ravel()[0])
        if not np.isfinite(x):
            raise EvalError(f"depreciation: {name} نباید نامتناهی باشد")
        return x

    def depreciation(it, a):
        if len(a) < 4 or len(a) % 2:
            raise EvalError(
                "depreciation چهار ورودی و گزینه‌های نام-مقدار "
                "می‌خواهد: [dep, info] = depreciation(cost, salvage, "
                "life, method, 'Factor', 2, 'Units', units)")
        cost = scalar(a[0], "cost (بهای تمام‌شده)")
        salvage = scalar(a[1], "salvage (ارزش اسقاط)")
        life_f = scalar(a[2], "life (عمر مفید، سال)")
        method = H["text_of"](a[3])
        if method is None:
            raise EvalError("depreciation: روش method رشته است: "
                            "'straight' یا 'declining' یا 'syd' یا "
                            "'units' یا 'macrs'")
        method = method.strip().lower()
        aliases = {"sl": "straight", "straightline": "straight",
                   "db": "declining", "ddb": "declining",
                   "sumofyears": "syd", "uop": "units",
                   "production": "units"}
        method = aliases.get(method, method)
        if method not in ("straight", "declining", "syd", "units",
                          "macrs"):
            raise EvalError("depreciation: روش method یکی از "
                            "'straight' و 'declining' و 'syd' و "
                            "'units' و 'macrs' است")
        if cost <= 0:
            raise EvalError("depreciation: بهای تمام‌شده cost باید "
                            "مثبت باشد")
        if salvage < 0 or salvage >= cost:
            raise EvalError("depreciation: ارزش اسقاط salvage میان 0 "
                            "و cost است")
        if life_f != int(life_f) or life_f < 1:
            raise EvalError("depreciation: عمر مفید life عدد صحیح "
                            "مثبت است")
        life = int(life_f)
        opts = name_value("depreciation", a[4:], ["Factor", "Units"])
        factor = scalar(opts["Factor"], "Factor (ضریب نزولی)") \
            if "Factor" in opts else 2.0
        if factor <= 0:
            raise EvalError("depreciation: ضریب Factor باید مثبت باشد")

        basis = cost - salvage
        if method == "straight":
            dep = np.full(life, basis / life)
        elif method == "syd":
            weights = np.arange(life, 0, -1, dtype=float)
            dep = basis * weights / np.sum(weights)
        elif method == "declining":
            dep = np.zeros(life)
            book = cost
            for k in range(life):
                remaining = life - k
                db = book * factor / life
                sl = (book - salvage) / remaining
                charge = max(db, sl)
                charge = min(charge, book - salvage)
                dep[k] = charge
                book -= charge
        elif method == "units":
            if "Units" not in opts:
                raise EvalError("depreciation: روش 'units' گزینهٔ "
                                "'Units' می‌خواهد (تولید هر دوره)")
            arr = as_array(opts["Units"])
            if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
                raise EvalError("depreciation: Units باید بردار عددی "
                                "حقیقی باشد")
            units = np.asarray(arr, dtype=float)
            if units.size == 0 or min(units.shape) != 1:
                raise EvalError("depreciation: Units بردار ناتهی است")
            units = units.ravel()
            if not np.all(np.isfinite(units)) or np.any(units < 0) \
                    or np.sum(units) <= 0:
                raise EvalError("depreciation: Units نامنفی با مجموع "
                                "مثبت است")
            dep = basis * units / np.sum(units)
        else:  # macrs
            if salvage != 0:
                raise EvalError("depreciation: در MACRS ارزش اسقاط از "
                                "مبنا کم نمی‌شود؛ salvage را صفر بده")
            if life not in (3, 5, 7, 10, 15, 20):
                raise EvalError("depreciation: دورهٔ بازیافت MACRS "
                                "یکی از 3 و 5 و 7 و 10 و 15 و 20 سال است")
            dep = np.zeros(life + 1)
            book = cost
            for k in range(1, life + 2):
                db = book * (2.0 if life <= 10 else 1.5) / life
                if k == 1:
                    db *= 0.5  # half-year convention
                    sl = book / life * 0.5
                else:
                    # Recovery already elapsed: k - 1.5 years.
                    sl = book / (life - k + 1.5)
                charge = min(max(db, sl), book)
                dep[k - 1] = charge
                book -= charge
        book_value = cost - np.cumsum(dep)
        fields = ["bookValue", "accumulated", "totalDepreciation",
                  "method", "rate"]
        row = {
            "bookValue": book_value.reshape(1, -1),
            "accumulated": np.cumsum(dep).reshape(1, -1),
            "totalDepreciation": np.array([[float(np.sum(dep))]]),
            "method": method,
            "rate": np.array([[(factor if method == "declining" else
                                 2.0 if life <= 10 else 1.5) / life
                                if method in ("declining", "macrs")
                                else float("nan")]]),
        }
        return multi_out(it, [dep.reshape(1, -1),
                              StructArray(fields, [[row]])])

    return {"depreciation": (
        depreciation,
        "[dep, info] = depreciation(cost, salvage, life, method, "
        "'Factor', f, 'Units', units)\n"
        "جدول استهلاک سالانه: 'straight' خطی، 'declining' نزولی با "
        "ضریب f (پیش‌فرض 2، نزولی مضاعف) و گذار به خطی هرگاه بزرگ‌تر "
        "شود و کف ارزش اسقاط، 'syd' مجموع ارقام سنوات، 'units' "
        "واحدهای تولید متناسب با units هر دوره، و 'macrs' جدول "
        "مالیاتی MACRS با نزولی 200 درصد (150 درصد برای 15 و 20 سال) و قرارداد نیم‌سال و گذار به "
        "خطی در life+1 سال (دوره‌های 3 و 5 و 7 و 10 و 15 و 20؛ "
        "اسقاط صفر). info ارزش دفتری پایان هر سال و استهلاک انباشته "
        "را دارد.\n"
        "مثال: [dep, info] = depreciation(10000, 0, 5, 'macrs')",
        (-1, 2), "مالی و اقتصادسنجی")}
