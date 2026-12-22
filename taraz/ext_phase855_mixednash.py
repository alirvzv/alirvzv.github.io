"""Phase 855: mixednash -- mixed Nash equilibria plus QRE.

Stronger sibling of gametheory: for a bimatrix game (A, B) all
Nash equilibria of the nondegenerate game are found by support
enumeration (equal-size supports, indifference equations,
best-response verification) and each is certified by its
exploitability (the most either player gains by deviating).
With one matrix the zero-sum game is solved by linear
programming.  info also carries the logit quantal-response
equilibrium at precision lambda (softmax best responses, damped
fixed-point iteration): lambda=0 is uniform play and large
lambda approaches a Nash equilibrium, tracing the QRE branch.
"""
import itertools
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def matrix(v, name):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"mixednash: {name} ماتریس عددی است") \
                from None
        if arr.ndim != 2 or arr.size == 0:
            raise EvalError(f"mixednash: {name} ماتریس ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"mixednash: {name} متناهی است")
        return arr

    def softmax(z):
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    def exploitability(A, B, p, q):
        row_gain = float(np.max(A @ q) - p @ A @ q)
        col_gain = float(np.max(B.T @ p) - p @ B @ q)
        return max(row_gain, col_gain, 0.0)

    def mixednash(it, a):
        if not 1 <= len(a) <= 3:
            raise EvalError(
                "mixednash یک تا سه ورودی می‌خواهد: "
                "[eq, info] = mixednash(A, B, lambda) یا "
                "[eq, info] = mixednash(A) برای بازی مجموع‌صفر")
        A = matrix(a[0], "A")
        if A.shape[0] > 8 or A.shape[1] > 8:
            raise EvalError("mixednash: بازی دست‌کم ۸ در ۸ است")
        zero_sum = len(a) == 1 or H["text_of"](a[1]) is not None \
            if len(a) > 1 else True
        lam = 10.0
        B = None
        rest = list(a[1:])
        if rest and H["text_of"](rest[0]) is None:
            B = matrix(rest[0], "B")
            rest = rest[1:]
            zero_sum = False
        if rest:
            try:
                lam = float(H["scalar"](rest[0]))
            except Exception:
                raise EvalError("mixednash: lambda عدد اسکالر "
                                "است") from None
            if not math.isfinite(lam) or lam < 0:
                raise EvalError("mixednash: lambda نامنفی است")
        if zero_sum:
            B = -A
        if B.shape != A.shape:
            raise EvalError("mixednash: A و B هم‌اندازه‌اند")
        m, n = A.shape
        equilibria = []
        if zero_sum:
            from scipy.optimize import linprog
            # Row player: max v s.t. A^T p >= v, sum p = 1, p>=0.
            c = np.zeros(m + 1)
            c[-1] = -1.0
            a_ub = np.hstack([-A.T, np.ones((n, 1))])
            res = linprog(c, A_ub=a_ub, b_ub=np.zeros(n),
                          A_eq=np.array([[1.0] * m + [0.0]]),
                          b_eq=np.array([1.0]),
                          bounds=[(0, None)] * m + [(None, None)],
                          method="highs")
            if not res.success:
                raise EvalError("mixednash: حل برنامه‌ریزی خطی "
                                "بازی مجموع‌صفر ناکام ماند")
            p = np.maximum(res.x[:m], 0)
            p /= p.sum()
            # Column player: min w s.t. A q <= w, sum q = 1.
            c2 = np.zeros(n + 1)
            c2[-1] = 1.0
            a_ub2 = np.hstack([A, -np.ones((m, 1))])
            res2 = linprog(c2, A_ub=a_ub2, b_ub=np.zeros(m),
                           A_eq=np.array([[1.0] * n + [0.0]]),
                           b_eq=np.array([1.0]),
                           bounds=[(0, None)] * n + [(None, None)],
                           method="highs")
            if not res2.success:
                raise EvalError("mixednash: حل برنامه‌ریزی خطی "
                                "بازی مجموع‌صفر ناکام ماند")
            q = np.maximum(res2.x[:n], 0)
            q /= q.sum()
            equilibria.append((p, q))
        else:
            tol = 1e-9
            for k in range(1, min(m, n) + 1):
                for supp_p in itertools.combinations(range(m), k):
                    for supp_q in itertools.combinations(range(n), k):
                        # q makes row indifferent on supp_p.
                        M = np.zeros((k, k))
                        rhs = np.zeros(k)
                        for r in range(1, k):
                            M[r, :] = A[supp_p[r], list(supp_q)] \
                                - A[supp_p[0], list(supp_q)]
                        M[0, :] = 1.0
                        rhs[0] = 1.0
                        try:
                            q_supp = np.linalg.solve(M, rhs)
                        except np.linalg.LinAlgError:
                            continue
                        M2 = np.zeros((k, k))
                        rhs2 = np.zeros(k)
                        for r in range(1, k):
                            M2[r, :] = B[list(supp_p), supp_q[r]] \
                                - B[list(supp_p), supp_q[0]]
                        M2[0, :] = 1.0
                        rhs2[0] = 1.0
                        try:
                            p_supp = np.linalg.solve(M2, rhs2)
                        except np.linalg.LinAlgError:
                            continue
                        if np.any(q_supp < -1e-9) \
                                or np.any(p_supp < -1e-9):
                            continue
                        p = np.zeros(m)
                        q = np.zeros(n)
                        p[list(supp_p)] = np.maximum(p_supp, 0)
                        q[list(supp_q)] = np.maximum(q_supp, 0)
                        if p.sum() == 0 or q.sum() == 0:
                            continue
                        p /= p.sum()
                        q /= q.sum()
                        if exploitability(A, B, p, q) > 1e-7:
                            continue
                        if any(np.max(np.abs(p - p0)) < 1e-7
                               and np.max(np.abs(q - q0)) < 1e-7
                               for p0, q0 in equilibria):
                            continue
                        equilibria.append((p, q))
            if not equilibria:
                raise EvalError(
                    "mixednash: هیچ تعادل نشی با شمارش تکیه‌گاه "
                    "یافت نشد (بازی شاید تباهیده است)")
        pure = []
        for i in range(m):
            for j in range(n):
                if A[i, j] >= np.max(A[:, j]) - 1e-12 \
                        and B[i, j] >= np.max(B[i, :]) - 1e-12:
                    pure.append([i + 1, j + 1])
        # Logit QRE by damped fixed-point iteration.
        p_qre = np.full(m, 1.0 / m)
        q_qre = np.full(n, 1.0 / n)
        for _ in range(100000):
            p_new = softmax(lam * (A @ q_qre))
            q_new = softmax(lam * (B.T @ p_qre))
            step = max(np.max(np.abs(p_new - p_qre)),
                       np.max(np.abs(q_new - q_qre)))
            p_qre = 0.5 * p_qre + 0.5 * p_new
            q_qre = 0.5 * q_qre + 0.5 * q_new
            if step < 1e-13:
                break
        p0, q0 = equilibria[0]
        all_row = np.array([p for p, q in equilibria])
        all_col = np.array([q for p, q in equilibria])
        expl = [exploitability(A, B, p, q) for p, q in equilibria]
        fields = ["rowMix", "colMix", "rowPayoff", "colPayoff",
                  "value", "nEquilibria", "allRowMix", "allColMix",
                  "exploitability", "pureNash", "qreRow", "qreCol",
                  "qreExploitability", "lambda"]
        eq = StructArray(fields, [[{
            "rowMix": np.array([p0], dtype=float),
            "colMix": np.array([q0], dtype=float),
            "rowPayoff": num(p0 @ A @ q0),
            "colPayoff": num(p0 @ B @ q0),
            "value": num(p0 @ A @ q0) if zero_sum
            else num(float("nan")),
            "nEquilibria": num(len(equilibria)),
            "allRowMix": all_row,
            "allColMix": all_col,
            "exploitability": np.array([expl], dtype=float),
            "pureNash": np.array(pure, dtype=float) if pure
            else np.empty((0, 2)),
            "qreRow": np.array([p_qre], dtype=float),
            "qreCol": np.array([q_qre], dtype=float),
            "qreExploitability": num(
                exploitability(A, B, p_qre, q_qre)),
            "lambda": num(lam),
        }]])
        info = StructArray(["zeroSum", "gameSize"], [[{
            "zeroSum": num(1 if zero_sum else 0),
            "gameSize": np.array([[m, n]], dtype=float),
        }]])
        return multi_out(it, [eq, info])

    return {"mixednash": (
        mixednash,
        "[eq, info] = mixednash(A, B, lambda)  یا  [eq, info] = "
        "mixednash(A)\n"
        "تعادل نش مختلط بازی دوماتریسی (A,B) تا ۸ در ۸: همهٔ "
        "تعادل‌های بازی نامنحط با شمارش تکیه‌گاه هم‌اندازه، حل "
        "معادلات بی‌تفاوتی و راستی‌آزمایی بهترین پاسخ یافت "
        "می‌شوند و هر یک با بهره‌برداری‌پذیری‌اش (بیشترین سود "
        "انحراف یک‌جانبه) گواهی می‌شود؛ با یک ماتریس، بازی "
        "مجموع‌صفر با برنامه‌ریزی خطی حل و ارزش بازی داده "
        "می‌شود. eq راهبردهای مختلط نخستین تعادل، همهٔ تعادل‌ها "
        "سطر‌به‌سطر، تعادل‌های خالص و تعادل پاسخ کوانتال لاجیت "
        "در دقت lambda را دارد: lambda صفر بازی یکنواخت است و "
        "lambda بزرگ به تعادل نش میل می‌کند. این گونهٔ قوی‌تر "
        "gametheory است با گواهی بهره‌برداری و شاخهٔ QRE.\n"
        "مثال: [eq, info] = mixednash([3 0; 5 1], [3 5; 0 1], 5)",
        (-1, 2), "ورزش و بازی")}
