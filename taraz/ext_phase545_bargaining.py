"""Phase 545: Nash bargaining and Rubinstein offers (bargaining).

Linear frontier (pie of size total over disagreement point d):
gains split in proportion to bargaining weights.  Discrete
frontier: the feasible utility pair maximizing the weighted Nash
product, with the Kalai-Smorodinsky point reported alongside.
Rubinstein alternating offers with discount factors gives the
subgame-perfect split of the pie.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def pair(v, name):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError(f"bargaining: {name} باید بردار عددی حقیقی "
                            "باشد")
        arr = np.asarray(arr, dtype=float)
        if arr.size != 2 or min(arr.shape) != 1:
            raise EvalError(f"bargaining: {name} دو مقدار دارد، یکی "
                            "برای هر طرف")
        flat = arr.ravel()
        if not np.all(np.isfinite(flat)):
            raise EvalError(f"bargaining: {name} نباید نامتناهی باشد")
        return flat

    def bargaining(it, a):
        if len(a) < 2:
            raise EvalError(
                "bargaining دست‌کم دو ورودی می‌خواهد: [x, info] = "
                "bargaining(d, total) یا bargaining(d, U)")
        d = pair(a[0], "d (نقطهٔ عدم توافق)")
        rest = list(a[2:])
        if len(rest) % 2:
            raise EvalError("bargaining: گزینه‌ها جفت نام-مقدارند: "
                            "'Weights', [0.75 0.25]")
        opts = name_value("bargaining", rest,
                          ["Weights", "Model", "Discount"])
        weights = pair(opts["Weights"], "Weights (وزن چانه‌زنی)") \
            if "Weights" in opts else np.array([0.5, 0.5])
        if np.any(weights <= 0):
            raise EvalError("bargaining: وزن‌های چانه‌زنی مثبت‌اند")
        weights = weights / np.sum(weights)
        model = "nash"
        if "Model" in opts:
            model = H["text_of"](opts["Model"])
            if model is None or model.strip().lower() not in (
                    "nash", "rubinstein"):
                raise EvalError("bargaining: Model یکی از 'nash' و "
                                "'rubinstein' است")
            model = model.strip().lower()

        second = as_array(a[1])
        if not isinstance(second, np.ndarray) or np.iscomplexobj(second):
            raise EvalError("bargaining: ورودی دوم اندازهٔ کیک total "
                            "(اسکالر) یا ماتریس جفت‌های مطلوبیت شدنی "
                            "U است")
        second = np.asarray(second, dtype=float)
        if not np.all(np.isfinite(second)):
            raise EvalError("bargaining: ورودی دوم نباید نامتناهی باشد")

        if model == "rubinstein":
            if second.size != 1:
                raise EvalError("bargaining: شیوهٔ 'rubinstein' اندازهٔ "
                                "کیک total اسکالر می‌خواهد")
            if "Discount" not in opts:
                raise EvalError("bargaining: شیوهٔ 'rubinstein' گزینهٔ "
                                "'Discount' می‌خواهد: عامل تنزیل هر طرف")
            disc = pair(opts["Discount"], "Discount (عامل تنزیل)")
            if np.any(disc < 0) or np.any(disc >= 1):
                raise EvalError("bargaining: عامل‌های تنزیل میان 0 و "
                                "کمتر از 1 هستند")
            total = float(second.ravel()[0])
            surplus = total - np.sum(d)
            if surplus <= 0:
                raise EvalError("bargaining: کیک از مجموع نقطهٔ عدم "
                                "توافق بزرگ‌تر نیست؛ مازادی برای تقسیم "
                                "نیست")
            # First proposer (party 1) share of the surplus.
            share1 = (1 - disc[1]) / (1 - disc[0] * disc[1])
            gains = surplus * np.array([share1, 1 - share1])
            x = d + gains
            fields = ["gains", "surplus", "shares", "model"]
            row = {
                "gains": gains.reshape(1, -1),
                "surplus": np.array([[surplus]]),
                "shares": (gains / surplus).reshape(1, -1),
                "model": model,
            }
            return multi_out(it, [x.reshape(1, -1),
                                  StructArray(fields, [[row]])])

        if second.size == 1:
            total = float(second.ravel()[0])
            surplus = total - np.sum(d)
            if surplus <= 0:
                raise EvalError("bargaining: کیک از مجموع نقطهٔ عدم "
                                "توافق بزرگ‌تر نیست؛ مازادی برای تقسیم "
                                "نیست")
            gains = weights * surplus
            x = d + gains
            product = float(np.prod(gains ** weights))
            fields = ["gains", "surplus", "shares", "nashProduct",
                      "model"]
            row = {
                "gains": gains.reshape(1, -1),
                "surplus": np.array([[surplus]]),
                "shares": weights.reshape(1, -1),
                "nashProduct": np.array([[product]]),
                "model": model,
            }
            return multi_out(it, [x.reshape(1, -1),
                                  StructArray(fields, [[row]])])

        U = second
        if U.ndim != 2 or U.shape[1] != 2 or U.shape[0] == 0:
            raise EvalError("bargaining: U ماتریس جفت‌های مطلوبیت شدنی "
                            "است؛ هر سطر یک جفت [u1 u2]")
        gains_all = U - d
        feasible = np.all(gains_all > 0, axis=1)
        if not np.any(feasible):
            raise EvalError("bargaining: هیچ جفت شدنی بر نقطهٔ عدم "
                            "توافق برای هر دو طرف چیره نیست")
        products = np.where(
            feasible,
            np.exp(np.sum(weights * np.log(np.maximum(gains_all, 1e-300)),
                          axis=1)),
            -np.inf)
        best = int(np.argmax(products))
        x = U[best]
        gains = gains_all[best]
        # Kalai-Smorodinsky: farthest along the ray to the ideal point.
        ideal = np.max(np.where(feasible[:, None], U, -np.inf), axis=0)
        span = ideal - d
        ratios = np.where(feasible,
                          np.min(gains_all / span, axis=1), -np.inf)
        ks = int(np.argmax(ratios))
        fields = ["gains", "nashProduct", "chosenIndex", "idealPoint",
                  "ksPoint", "ksIndex", "model"]
        row = {
            "gains": gains.reshape(1, -1),
            "nashProduct": np.array([[float(products[best])]]),
            "chosenIndex": np.array([[float(best + 1)]]),
            "idealPoint": ideal.reshape(1, -1),
            "ksPoint": U[ks].reshape(1, -1),
            "ksIndex": np.array([[float(ks + 1)]]),
            "model": model,
        }
        return multi_out(it, [x.reshape(1, -1),
                              StructArray(fields, [[row]])])

    return {"bargaining": (
        bargaining,
        "[x, info] = bargaining(d, total, 'Weights', w) یا "
        "bargaining(d, U) یا bargaining(d, total, 'Model', "
        "'rubinstein', 'Discount', delta)\n"
        "چانه‌زنی نش: d نقطهٔ عدم توافق دو طرف است. با کیک total و "
        "مرز خطی، مازاد بر d به نسبت وزن‌های چانه‌زنی w (پیش‌فرض "
        "برابر) تقسیم می‌شود. با ماتریس U جفت‌های مطلوبیت شدنی، جفتی "
        "برگزیده می‌شود که حاصل‌ضرب نش موزون را بیشینه کند و info "
        "نقطهٔ کالای-اسمورودینسکی و نقطهٔ ایده‌آل را هم دارد. شیوهٔ "
        "'rubinstein' پیشنهادهای متناوب با عامل تنزیل هر طرف است و "
        "سهم پیشنهاددهندهٔ نخست از مازاد (1-delta2)/(1-delta1*delta2) "
        "می‌شود.\n"
        "مثال: [x, info] = bargaining([1 2], 10, 'Weights', "
        "[0.75 0.25])",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
