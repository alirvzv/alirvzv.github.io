"""Phase 543: Nash equilibria, pure and mixed (gametheory).

gametheory(A) solves the zero-sum game by linear programming
(scipy HiGHS): game value and optimal mixed strategies.
gametheory(A, B) finds Nash equilibria of the bimatrix game by
support enumeration (equal-size supports, indifference systems,
best-response verification), which recovers every equilibrium of a
nondegenerate game up to 8x8.  Pure equilibria are always listed.
"""
from itertools import combinations


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def mat(v, name):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError(f"gametheory: {name} باید ماتریس عددی حقیقی "
                            "باشد")
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.size == 0:
            raise EvalError(f"gametheory: {name} ماتریس پیامد ناتهی است؛ "
                            "سطر راهبرد بازیکن سطری و ستون راهبرد "
                            "بازیکن ستونی")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"gametheory: {name} نباید نامتناهی باشد")
        return arr

    def pure_nash(A, B):
        m, n = A.shape
        out = []
        for i in range(m):
            for j in range(n):
                if A[i, j] >= np.max(A[:, j]) - 1e-12 \
                        and B[i, j] >= np.max(B[i, :]) - 1e-12:
                    out.append([i + 1.0, j + 1.0])
        return np.array(out, dtype=float).reshape(-1, 2)

    def clean_mix(x, size, support):
        full = np.zeros(size)
        full[list(support)] = x
        if np.any(full < -1e-9):
            return None
        full = np.maximum(full, 0)
        total = np.sum(full)
        if total <= 0:
            return None
        return full / total

    def support_enumeration(A, B):
        m, n = A.shape
        equilibria = []
        for k in range(1, min(m, n) + 1):
            for rows in combinations(range(m), k):
                for cols in combinations(range(n), k):
                    # Column mix y on cols: rows indifferent.
                    M = np.zeros((k, k))
                    rhs = np.zeros(k)
                    for r in range(k - 1):
                        M[r] = A[rows[r], list(cols)] \
                            - A[rows[r + 1], list(cols)]
                    M[k - 1] = 1.0
                    rhs[k - 1] = 1.0
                    try:
                        y_sup = np.linalg.solve(M, rhs)
                    except np.linalg.LinAlgError:
                        continue
                    y = clean_mix(y_sup, n, cols)
                    if y is None:
                        continue
                    # Row mix x on rows: columns indifferent.
                    M2 = np.zeros((k, k))
                    rhs2 = np.zeros(k)
                    for c in range(k - 1):
                        M2[c] = B[list(rows), cols[c]] \
                            - B[list(rows), cols[c + 1]]
                    M2[k - 1] = 1.0
                    rhs2[k - 1] = 1.0
                    try:
                        x_sup = np.linalg.solve(M2, rhs2)
                    except np.linalg.LinAlgError:
                        continue
                    x = clean_mix(x_sup, m, rows)
                    if x is None:
                        continue
                    row_pay = A @ y
                    col_pay = x @ B
                    if np.max(row_pay) > x @ row_pay + 1e-8:
                        continue
                    if np.max(col_pay) > col_pay @ y + 1e-8:
                        continue
                    key = tuple(np.round(np.concatenate([x, y]), 8))
                    if any(tuple(np.round(np.concatenate([ex, ey]), 8))
                           == key for ex, ey in equilibria):
                        continue
                    equilibria.append((x, y))
        return equilibria

    def gametheory(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "gametheory یک یا دو ورودی می‌خواهد: eq = "
                "gametheory(A) برای بازی مجموع‌صفر یا eq = "
                "gametheory(A, B) برای بازی دوماتریسی")
        A = mat(a[0], "A (پیامد بازیکن سطری)")
        m, n = A.shape
        if len(a) == 1:
            from scipy.optimize import linprog
            # Row player: max v s.t. A' x >= v, sum x = 1, x >= 0.
            c = np.concatenate([np.zeros(m), [-1.0]])
            a_ub = np.hstack([-A.T, np.ones((n, 1))])
            res = linprog(c, A_ub=a_ub, b_ub=np.zeros(n),
                          A_eq=np.concatenate([np.ones(m), [0.0]])
                          .reshape(1, -1), b_eq=np.array([1.0]),
                          bounds=[(0, None)] * m + [(None, None)],
                          method="highs")
            if not res.success:
                raise EvalError("gametheory: حل برنامهٔ خطی بازی "
                                "مجموع‌صفر ناکام ماند")
            x = np.maximum(res.x[:m], 0)
            x = x / np.sum(x)
            # Column player: min u s.t. A y <= u, sum y = 1, y >= 0.
            c2 = np.concatenate([np.zeros(n), [1.0]])
            a_ub2 = np.hstack([A, -np.ones((m, 1))])
            res2 = linprog(c2, A_ub=a_ub2, b_ub=np.zeros(m),
                           A_eq=np.concatenate([np.ones(n), [0.0]])
                           .reshape(1, -1), b_eq=np.array([1.0]),
                           bounds=[(0, None)] * n + [(None, None)],
                           method="highs")
            if not res2.success:
                raise EvalError("gametheory: حل برنامهٔ خطی بازی "
                                "مجموع‌صفر ناکام ماند")
            y = np.maximum(res2.x[:n], 0)
            y = y / np.sum(y)
            value = float(x @ A @ y)
            equilibria = [(x, y)]
            mode = "zero-sum"
            B = -A
        else:
            B = mat(a[1], "B (پیامد بازیکن ستونی)")
            if B.shape != A.shape:
                raise EvalError("gametheory: A و B هم‌اندازه‌اند")
            if m > 8 or n > 8:
                raise EvalError("gametheory: شمارش تکیه‌گاه بازی "
                                "دوماتریسی تا 8x8 است")
            equilibria = support_enumeration(A, B)
            mode = "bimatrix"
            value = float("nan")
            x = equilibria[0][0] if equilibria else np.zeros(m)
            y = equilibria[0][1] if equilibria else np.zeros(n)
        pure = pure_nash(A, B)
        if equilibria:
            row_strats = np.array([e[0] for e in equilibria])
            col_strats = np.array([e[1] for e in equilibria])
            row_pay = np.array([e[0] @ A @ e[1] for e in equilibria])
            col_pay = np.array([e[0] @ B @ e[1] for e in equilibria])
        else:
            row_strats = np.zeros((0, m))
            col_strats = np.zeros((0, n))
            row_pay = np.zeros(0)
            col_pay = np.zeros(0)
        fields = ["mode", "value", "rowMix", "colMix", "pureNash",
                  "rowStrategies", "colStrategies", "rowPayoffs",
                  "colPayoffs", "equilibriumCount"]
        row = {
            "mode": mode,
            "value": np.array([[value]]),
            "rowMix": x.reshape(1, -1),
            "colMix": y.reshape(1, -1),
            "pureNash": pure,
            "rowStrategies": row_strats,
            "colStrategies": col_strats,
            "rowPayoffs": row_pay.reshape(-1, 1),
            "colPayoffs": col_pay.reshape(-1, 1),
            "equilibriumCount": np.array([[float(len(equilibria))]]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [info, info])

    return {"gametheory": (
        gametheory,
        "eq = gametheory(A) یا eq = gametheory(A, B)\n"
        "تعادل نش: با یک ماتریس، بازی مجموع‌صفر با برنامه‌ریزی خطی حل "
        "می‌شود و eq.value ارزش بازی و eq.rowMix و eq.colMix راهبردهای "
        "مختلط بهینهٔ دو بازیکن‌اند. با دو ماتریس پیامد A و B (تا "
        "8x8)، همهٔ تعادل‌های نش بازی نامنحط با شمارش تکیه‌گاه و "
        "راستی‌آزمایی بهترین پاسخ یافت می‌شوند و eq.rowStrategies و "
        "eq.colStrategies سطر‌به‌سطر آن‌ها و پیامد هر تعادل را دارند. "
        "eq.pureNash در هر دو شیوه تعادل‌های خالص [سطر ستون] است.\n"
        "مثال: eq = gametheory([1 -1; -1 1])",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
