"""Phase 541: PROMETHEE I and II (promethee).

Preference functions: 'usual' (any strict advantage counts fully),
'linear' (V-shape between indifference q and preference p), 'level'
(half preference between q and p), 'gaussian' (sigma = p).  Net
flow phi ranks completely (PROMETHEE II); phi+ and phi- together
expose incomparabilities (PROMETHEE I).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def promethee(it, a):
        if len(a) < 3:
            raise EvalError(
                "promethee دست‌کم سه ورودی می‌خواهد: [phi, info] = "
                "promethee(X, weights, types, 'Preference', 'linear', "
                "'Q', q, 'P', p)")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError("promethee: X باید ماتریس عددی حقیقی باشد")
        X = np.asarray(arr, dtype=float)
        if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] == 0:
            raise EvalError("promethee: X دست‌کم دو گزینه (سطر) و یک "
                            "معیار (ستون) دارد")
        if not np.all(np.isfinite(X)):
            raise EvalError("promethee: X نباید نامتناهی باشد")
        m, k = X.shape
        warr = as_array(a[1])
        if not isinstance(warr, np.ndarray) or np.iscomplexobj(warr):
            raise EvalError("promethee: weights باید بردار عددی حقیقی "
                            "باشد")
        w = np.asarray(warr, dtype=float)
        if w.size == 0 or min(w.shape) != 1:
            raise EvalError("promethee: weights بردار ناتهی است")
        w = w.ravel()
        if len(w) != k:
            raise EvalError("promethee: weights برای هر معیار یک وزن دارد")
        if np.any(w < 0) or np.sum(w) <= 0 \
                or not np.all(np.isfinite(w)):
            raise EvalError("promethee: وزن‌ها نامنفی با مجموع مثبت‌اند")
        w = w / np.sum(w)
        text = H["text_of"](a[2])
        if text is not None:
            chars = text.strip().lower().replace(" ", "")
            if len(chars) != k or any(c not in "bc" for c in chars):
                raise EvalError("promethee: types رشته‌ای از b (سود) و "
                                "c (هزینه) یا بردار 1 و ‎-1‎ است")
            types = np.array([1.0 if c == "b" else -1.0 for c in chars])
        else:
            tarr = as_array(a[2])
            if not isinstance(tarr, np.ndarray) or np.iscomplexobj(tarr):
                raise EvalError("promethee: types بردار 1 (سود) و ‎-1‎ "
                                "(هزینه) یا رشتهٔ b/c است")
            types = np.asarray(tarr, dtype=float)
            if types.size == 0 or min(types.shape) != 1:
                raise EvalError("promethee: types بردار ناتهی است")
            types = types.ravel()
            if len(types) != k or np.any(~np.isin(types, [1.0, -1.0])):
                raise EvalError("promethee: types برای هر معیار 1 (سود) "
                                "یا ‎-1‎ (هزینه) است")
        rest = list(a[3:])
        if len(rest) % 2:
            raise EvalError("promethee: گزینه‌ها جفت نام-مقدارند")
        opts = name_value("promethee", rest, ["Preference", "Q", "P"])
        pref = "usual"
        if "Preference" in opts:
            pref = H["text_of"](opts["Preference"])
            if pref is None:
                raise EvalError("promethee: Preference رشته است: "
                                "'usual' یا 'linear' یا 'level' یا "
                                "'gaussian'")
            pref = pref.strip().lower()
            if pref not in ("usual", "linear", "level", "gaussian"):
                raise EvalError("promethee: Preference یکی از 'usual' و "
                                "'linear' و 'level' و 'gaussian' است")

        def threshold(name, default):
            if name not in opts:
                return np.full(k, default)
            arr = as_array(opts[name])
            if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
                raise EvalError(f"promethee: {name} عددی است")
            vals = np.asarray(arr, dtype=float)
            if vals.size == 1:
                return np.full(k, float(vals.ravel()[0]))
            if min(vals.shape) != 1 or vals.size != k:
                raise EvalError(f"promethee: {name} یا اسکالر است یا "
                                "برای هر معیار یک مقدار دارد")
            return vals.ravel()

        q = threshold("Q", 0.0)
        p = threshold("P", 1.0)
        if np.any(q < 0) or np.any(p <= 0) or np.any(p <= q):
            raise EvalError("promethee: آستانه‌ها 0 <= Q < P می‌خواهند")
        Y = X * types  # larger is better on every criterion

        def preference(d, j):
            if d <= 0:
                return 0.0
            if pref == "usual":
                return 1.0
            if pref == "linear":
                if d <= q[j]:
                    return 0.0
                if d >= p[j]:
                    return 1.0
                return (d - q[j]) / (p[j] - q[j])
            if pref == "level":
                if d <= q[j]:
                    return 0.0
                if d <= p[j]:
                    return 0.5
                return 1.0
            return 1.0 - np.exp(-d * d / (2 * p[j] ** 2))

        pi = np.zeros((m, m))
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                pi[i, j] = np.sum(w * np.array(
                    [preference(Y[i, c] - Y[j, c], c)
                     for c in range(k)]))
        phi_plus = np.sum(pi, axis=1) / (m - 1)
        phi_minus = np.sum(pi, axis=0) / (m - 1)
        phi = phi_plus - phi_minus
        ranking = np.argsort(-phi, kind="stable") + 1
        # PROMETHEE I incomparability: higher phi+ but also higher phi-.
        incomparable = np.zeros((m, m), dtype=bool)
        for i in range(m):
            for j in range(m):
                if i != j and phi_plus[i] > phi_plus[j] \
                        and phi_minus[i] > phi_minus[j]:
                    incomparable[i, j] = True
                    incomparable[j, i] = True
        fields = ["phiPlus", "phiMinus", "ranking", "preferenceIndex",
                  "incomparable", "weights"]
        row = {
            "phiPlus": phi_plus.reshape(-1, 1),
            "phiMinus": phi_minus.reshape(-1, 1),
            "ranking": ranking.astype(float).reshape(1, -1),
            "preferenceIndex": pi,
            "incomparable": incomparable,
            "weights": w.reshape(1, -1),
        }
        return multi_out(it, [phi.reshape(-1, 1),
                              StructArray(fields, [[row]])])

    return {"promethee": (
        promethee,
        "[phi, info] = promethee(X, weights, types, 'Preference', "
        "kind, 'Q', q, 'P', p)\n"
        "پرومته: سطرهای X گزینه و ستون‌ها معیارند؛ types سود 1 و "
        "هزینه ‎-1‎ یا رشتهٔ b/c است. تابع ترجیح هر معیار 'usual' "
        "(هر برتری سخت، ترجیح کامل؛ پیش‌فرض)، 'linear' خطی میان "
        "آستانهٔ بی‌تفاوتی Q و ترجیح P، 'level' نیم‌ترجیح میان آن دو، "
        "یا 'gaussian' با سیگمای P است؛ Q و P اسکالر یا برای هر معیار "
        "جدا. phi جریان خالص پرومتهٔ دو و رتبه‌بندی کامل است؛ info "
        "جریان‌های مثبت و منفی، شاخص ترجیح دوبه‌دو و ناسنجیدگی‌های "
        "پرومتهٔ یک را دارد.\n"
        "مثال: [phi, info] = promethee([10 0; 9 9; 0 10], "
        "[0.6 0.4], [1 1])",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
