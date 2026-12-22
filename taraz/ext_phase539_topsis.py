"""Phase 539: TOPSIS (topsis).

Vector normalization, weighted matrix, Euclidean distances to the
positive and negative ideal solutions, closeness coefficient.
types marks benefit (+1) and cost (-1) criteria, or a string of
'b'/'c' characters.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def inputs(a, fname):
        if len(a) != 3:
            raise EvalError(
                f"{fname} سه ورودی می‌خواهد: [score, info] = "
                f"{fname}(X, weights, types)؛ سطرهای X گزینه و "
                "ستون‌هایش معیارند")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError(f"{fname}: X باید ماتریس عددی حقیقی باشد")
        X = np.asarray(arr, dtype=float)
        if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] == 0:
            raise EvalError(f"{fname}: X دست‌کم دو گزینه (سطر) و یک "
                            "معیار (ستون) دارد")
        if not np.all(np.isfinite(X)):
            raise EvalError(f"{fname}: X نباید نامتناهی باشد")
        warr = as_array(a[1])
        if not isinstance(warr, np.ndarray) or np.iscomplexobj(warr):
            raise EvalError(f"{fname}: weights باید بردار عددی حقیقی "
                            "باشد")
        w = np.asarray(warr, dtype=float)
        if w.size == 0 or min(w.shape) != 1:
            raise EvalError(f"{fname}: weights بردار ناتهی است")
        w = w.ravel()
        if len(w) != X.shape[1]:
            raise EvalError(f"{fname}: weights برای هر معیار یک وزن دارد")
        if np.any(w < 0) or np.sum(w) <= 0 \
                or not np.all(np.isfinite(w)):
            raise EvalError(f"{fname}: وزن‌ها نامنفی با مجموع مثبت‌اند")
        w = w / np.sum(w)
        text = H["text_of"](a[2])
        if text is not None:
            chars = text.strip().lower().replace(" ", "")
            if len(chars) != X.shape[1] or any(c not in "bc"
                                               for c in chars):
                raise EvalError(f"{fname}: types رشته‌ای از b (سود) و "
                                "c (هزینه) به طول شمار معیارهاست، یا "
                                "بردار 1 و ‎-1‎")
            types = np.array([1.0 if c == "b" else -1.0 for c in chars])
        else:
            tarr = as_array(a[2])
            if not isinstance(tarr, np.ndarray) or np.iscomplexobj(tarr):
                raise EvalError(f"{fname}: types بردار 1 (سود) و ‎-1‎ "
                                "(هزینه) یا رشتهٔ b/c است")
            types = np.asarray(tarr, dtype=float)
            if types.size == 0 or min(types.shape) != 1:
                raise EvalError(f"{fname}: types بردار ناتهی است")
            types = types.ravel()
            if len(types) != X.shape[1] \
                    or np.any(~np.isin(types, [1.0, -1.0])):
                raise EvalError(f"{fname}: types برای هر معیار 1 (سود) "
                                "یا ‎-1‎ (هزینه) است")
        return X, w, types

    def topsis(it, a):
        X, w, types = inputs(a, "topsis")
        norms = np.sqrt(np.sum(X ** 2, axis=0))
        if np.any(norms == 0):
            raise EvalError("topsis: ستون معیاری که همهٔ گزینه‌ها در آن "
                            "صفرند نرمال نمی‌شود")
        weighted = (X / norms) * w
        ideal = np.where(types > 0, np.max(weighted, axis=0),
                         np.min(weighted, axis=0))
        anti = np.where(types > 0, np.min(weighted, axis=0),
                        np.max(weighted, axis=0))
        d_pos = np.sqrt(np.sum((weighted - ideal) ** 2, axis=1))
        d_neg = np.sqrt(np.sum((weighted - anti) ** 2, axis=1))
        closeness = d_neg / (d_pos + d_neg)
        ranking = np.argsort(-closeness, kind="stable") + 1
        ranks = np.empty(len(closeness), dtype=float)
        ranks[ranking - 1] = np.arange(1, len(closeness) + 1)
        fields = ["ranking", "ranks", "distToIdeal", "distToAntiIdeal",
                  "ideal", "antiIdeal", "weightedNormalized", "weights"]
        row = {
            "ranking": ranking.astype(float).reshape(1, -1),
            "ranks": ranks.reshape(-1, 1),
            "distToIdeal": d_pos.reshape(-1, 1),
            "distToAntiIdeal": d_neg.reshape(-1, 1),
            "ideal": ideal.reshape(1, -1),
            "antiIdeal": anti.reshape(1, -1),
            "weightedNormalized": weighted,
            "weights": w.reshape(1, -1),
        }
        return multi_out(it, [closeness.reshape(-1, 1),
                              StructArray(fields, [[row]])])

    return {"topsis": (
        topsis,
        "[closeness, info] = topsis(X, weights, types)\n"
        "تاپسیس: سطرهای X گزینه و ستون‌ها معیارند؛ types برای هر "
        "معیار 1 (سود، بیشتر بهتر) یا ‎-1‎ (هزینه، کمتر بهتر) یا "
        "رشتهٔ b/c است و وزن‌ها خودکار نرمال می‌شوند. پس از نرمال‌سازی "
        "برداری و وزن‌دهی، نزدیکی هر گزینه به جواب ایده‌آل مثبت و "
        "دوری از ایده‌آل منفی ضریب نزدیکی میان 0 و 1 می‌سازد؛ "
        "بزرگ‌تر بهتر. info رتبه‌بندی از بهترین، رتبهٔ هر گزینه، "
        "فاصله‌ها و دو ایده‌آل را دارد.\n"
        "مثال: [closeness, info] = topsis([10 5; 8 3], [0.6 0.4], "
        "[1 -1])",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
