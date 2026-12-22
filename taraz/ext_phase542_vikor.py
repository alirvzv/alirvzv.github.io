"""Phase 542: VIKOR compromise ranking (vikor).

S is group utility (weighted regret sum), R individual regret (worst
weighted criterion), Q blends them with weight v.  The compromise
set follows Opricovic's acceptable-advantage and acceptable-stability
conditions.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def vikor(it, a):
        if len(a) < 3:
            raise EvalError(
                "vikor دست‌کم سه ورودی می‌خواهد: [Q, info] = "
                "vikor(X, weights, types, 'V', 0.5)")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError("vikor: X باید ماتریس عددی حقیقی باشد")
        X = np.asarray(arr, dtype=float)
        if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] == 0:
            raise EvalError("vikor: X دست‌کم دو گزینه (سطر) و یک معیار "
                            "(ستون) دارد")
        if not np.all(np.isfinite(X)):
            raise EvalError("vikor: X نباید نامتناهی باشد")
        m, k = X.shape
        warr = as_array(a[1])
        if not isinstance(warr, np.ndarray) or np.iscomplexobj(warr):
            raise EvalError("vikor: weights باید بردار عددی حقیقی باشد")
        w = np.asarray(warr, dtype=float)
        if w.size == 0 or min(w.shape) != 1:
            raise EvalError("vikor: weights بردار ناتهی است")
        w = w.ravel()
        if len(w) != k:
            raise EvalError("vikor: weights برای هر معیار یک وزن دارد")
        if np.any(w < 0) or np.sum(w) <= 0 \
                or not np.all(np.isfinite(w)):
            raise EvalError("vikor: وزن‌ها نامنفی با مجموع مثبت‌اند")
        w = w / np.sum(w)
        text = H["text_of"](a[2])
        if text is not None:
            chars = text.strip().lower().replace(" ", "")
            if len(chars) != k or any(c not in "bc" for c in chars):
                raise EvalError("vikor: types رشته‌ای از b (سود) و c "
                                "(هزینه) یا بردار 1 و ‎-1‎ است")
            types = np.array([1.0 if c == "b" else -1.0 for c in chars])
        else:
            tarr = as_array(a[2])
            if not isinstance(tarr, np.ndarray) or np.iscomplexobj(tarr):
                raise EvalError("vikor: types بردار 1 (سود) و ‎-1‎ "
                                "(هزینه) یا رشتهٔ b/c است")
            types = np.asarray(tarr, dtype=float)
            if types.size == 0 or min(types.shape) != 1:
                raise EvalError("vikor: types بردار ناتهی است")
            types = types.ravel()
            if len(types) != k or np.any(~np.isin(types, [1.0, -1.0])):
                raise EvalError("vikor: types برای هر معیار 1 (سود) یا "
                                "‎-1‎ (هزینه) است")
        rest = list(a[3:])
        v = 0.5
        if rest and H["text_of"](rest[0]) is None:
            varr = as_array(rest[0])
            if not isinstance(varr, np.ndarray) or varr.size != 1:
                raise EvalError("vikor: v (وزن سود گروهی) اسکالر است")
            v = float(np.asarray(varr, dtype=float).ravel()[0])
            rest = rest[1:]
        if len(rest) % 2:
            raise EvalError("vikor: گزینه‌ها جفت نام-مقدارند: 'V', 0.5")
        opts = name_value("vikor", rest, ["V"])
        if "V" in opts:
            varr = as_array(opts["V"])
            if not isinstance(varr, np.ndarray) or varr.size != 1:
                raise EvalError("vikor: V (وزن سود گروهی) اسکالر است")
            v = float(np.asarray(varr, dtype=float).ravel()[0])
        if not 0 <= v <= 1:
            raise EvalError("vikor: وزن سود گروهی v میان 0 و 1 است")

        f_best = np.where(types > 0, np.max(X, axis=0),
                          np.min(X, axis=0))
        f_worst = np.where(types > 0, np.min(X, axis=0),
                           np.max(X, axis=0))
        span = np.abs(f_best - f_worst)
        regret = np.zeros_like(X)
        nonzero = span > 0
        regret[:, nonzero] = np.abs(f_best[nonzero] - X[:, nonzero]) \
            / span[nonzero]
        weighted = regret * w
        S = np.sum(weighted, axis=1)
        R = np.max(weighted, axis=1)

        def scaled(vals):
            lo, hi = np.min(vals), np.max(vals)
            if hi == lo:
                return np.zeros_like(vals)
            return (vals - lo) / (hi - lo)

        Q = v * scaled(S) + (1 - v) * scaled(R)
        ranking = np.argsort(Q, kind="stable") + 1
        # Compromise conditions (Opricovic).
        advantage = True
        if m > 1:
            advantage = bool(Q[ranking[1] - 1] - Q[ranking[0] - 1]
                             >= 1.0 / (m - 1))
        stability = bool(ranking[0] - 1 == int(np.argmin(S))
                         or ranking[0] - 1 == int(np.argmin(R)))
        if advantage and stability:
            compromise = ranking[:1]
        elif not stability:
            compromise = ranking[:2]
        else:
            limit = 1.0 / (m - 1)
            compromise = ranking[Q[ranking - 1] - Q[ranking[0] - 1]
                                 < limit]
        fields = ["S", "R", "ranking", "compromiseSet", "advantageOk",
                  "stabilityOk", "bestValues", "worstValues", "weights",
                  "v"]
        row = {
            "S": S.reshape(-1, 1),
            "R": R.reshape(-1, 1),
            "ranking": ranking.astype(float).reshape(1, -1),
            "compromiseSet": compromise.astype(float).reshape(1, -1),
            "advantageOk": H["logical_scalar"](advantage),
            "stabilityOk": H["logical_scalar"](stability),
            "bestValues": f_best.reshape(1, -1),
            "worstValues": f_worst.reshape(1, -1),
            "weights": w.reshape(1, -1),
            "v": np.array([[v]]),
        }
        return multi_out(it, [Q.reshape(-1, 1),
                              StructArray(fields, [[row]])])

    return {"vikor": (
        vikor,
        "[Q, info] = vikor(X, weights, types [, v])\n"
        "ویکور: سطرهای X گزینه و ستون‌ها معیارند؛ types سود 1 و هزینه "
        "‎-1‎ یا رشتهٔ b/c است. S سود گروهی (مجموع پشیمانی موزون) و R "
        "پشیمانی فردی (بدترین معیار موزون) و Q آمیزهٔ آن دو با وزن v "
        "برای سود گروهی (پیش‌فرض 0.5) است؛ کوچک‌تر بهتر. info هر سه "
        "شاخص، رتبه‌بندی، مجموعهٔ مصالحه بر پایهٔ دو شرط برتری پذیرفتنی "
        "و پایداری پذیرفتنی اپریچوویچ و برآورده‌شدن هر شرط را دارد.\n"
        "مثال: [Q, info] = vikor([10 0; 9 9; 0 10], [0.6 0.4], "
        "[1 1])",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
