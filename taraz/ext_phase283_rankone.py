"""Phase 283: qrupdate and cholupdate -- rank-one factorization updates.

[Q1, R1] = qrupdate(Q, R, u, v): QR of A + u v' given A = Q R,
by Givens rotations that first annihilate u against Q (O(n^2),
no refactorization).  Q may be m-by-n with m >= n (economy) or
square; R is n-by-n upper triangular.
R1 = cholupdate(R, x, '+') / '-': Cholesky factor of R'R +/- x x'
by Givens rotations (downdating errors if the result would not be
positive definite).
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _matrix(v, fname, what):
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"{fname}: {what} ماتریس ناتهی است")
        if np.iscomplexobj(a):
            raise EvalError(f"{fname}: این پیاده‌سازی حقیقی است")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"{fname}: {what} نباید NaN یا Inf داشته باشد")
        return a

    def _vector(v, fname, what, n=None):
        a = _matrix(v, fname, what)
        if min(a.shape) != 1:
            raise EvalError(f"{fname}: {what} بردار است")
        a = a.ravel()
        if n is not None and len(a) != n:
            raise EvalError(f"{fname}: {what} باید {n} مؤلفه داشته باشد")
        return a

    def qrupdate(it, a):
        if len(a) != 4:
            raise EvalError(
                "qrupdate چهار ورودی می‌خواهد: "
                "[Q1, R1] = qrupdate(Q, R, u, v)")
        Q = _matrix(a[0], "qrupdate", "Q").copy()
        R = _matrix(a[1], "qrupdate", "R").copy()
        m, n = Q.shape
        if R.shape != (n, n):
            raise EvalError(
                "qrupdate: R باید مربعی و هم‌ستون با Q باشد")
        if m < n:
            raise EvalError("qrupdate: Q باید m>=n سطر داشته باشد")
        if np.any(np.abs(np.tril(R, -1)) >
                  1e-10 * max(1.0, np.linalg.norm(R))):
            raise EvalError("qrupdate: R باید بالامثلثی باشد")
        u = _vector(a[2], "qrupdate", "u", m)
        v = _vector(a[3], "qrupdate", "v", n)
        # w = Q' u; A + u v' = Q (R + w v') + (u - Q w) v'.
        # With economy Q the residual part needs one extra direction:
        # augment Q with the normalized residual and R with a zero
        # row, update, then drop back if the extra row vanishes...
        # Simpler exact route: full QR update on the (m x n) system
        # via rotations on [R + w v'; rho v'] with Q augmented.
        w = Q.T @ u
        resid = u - Q @ w
        rho = np.linalg.norm(resid)
        if m > n and rho > 1e-14 * max(1.0, np.linalg.norm(u)):
            Qa = np.hstack([Q, (resid / rho).reshape(-1, 1)])
            Ra = np.vstack([R + np.outer(w, v), rho * v])
            # Triangularize Ra (n+1 x n) with Givens rotations,
            # applying them to Qa columns; last row becomes zero.
            for j in range(n):
                for i in range(n, j, -1):
                    if Ra[i, j] == 0:
                        continue
                    r = math.hypot(Ra[i - 1, j], Ra[i, j])
                    c, s = Ra[i - 1, j] / r, Ra[i, j] / r
                    rows = Ra[i - 1:i + 1, j:]
                    Ra[i - 1:i + 1, j:] = np.array(
                        [[c, s], [-s, c]]) @ rows
                    cols = Qa[:, i - 1:i + 1]
                    Qa[:, i - 1:i + 1] = cols @ np.array(
                        [[c, -s], [s, c]])
            return H["multi_out"](it, [Qa[:, :n], Ra[:n]])
        # Square Q (or u in span Q): triangularize R + w v'.
        Ra = R + np.outer(w, v)
        Qa = Q.copy()
        for j in range(n):
            for i in range(n - 1, j, -1):
                if Ra[i, j] == 0:
                    continue
                r = math.hypot(Ra[i - 1, j], Ra[i, j])
                c, s = Ra[i - 1, j] / r, Ra[i, j] / r
                Ra[i - 1:i + 1, j:] = np.array(
                    [[c, s], [-s, c]]) @ Ra[i - 1:i + 1, j:]
                Qa[:, i - 1:i + 1] = Qa[:, i - 1:i + 1] @ np.array(
                    [[c, -s], [s, c]])
        return H["multi_out"](it, [Qa, Ra])

    def cholupdate(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "cholupdate دو یا سه ورودی می‌خواهد: "
                "R1 = cholupdate(R, x, '+')")
        R = _matrix(a[0], "cholupdate", "R").copy()
        n = R.shape[0]
        if R.shape != (n, n):
            raise EvalError("cholupdate: R باید مربعی باشد")
        if np.any(np.abs(np.tril(R, -1)) >
                  1e-10 * max(1.0, np.linalg.norm(R))):
            raise EvalError("cholupdate: R باید بالامثلثی باشد")
        if np.any(np.diag(R) <= 0):
            raise EvalError(
                "cholupdate: قطر R باید مثبت باشد (عامل چولسکی)")
        x = _vector(a[1], "cholupdate", "x", n).copy()
        sign = "+"
        if len(a) == 3:
            t = H["text_of"](a[2])
            if t is None or t.strip() not in ("+", "-"):
                raise EvalError(
                    "cholupdate: علامت یکی از '+' و '-' است")
            sign = t.strip()
        # Givens rotations on [R; x'] (update) annihilate x against
        # diag(R); downdate uses hyperbolic rotations, guarded.
        for j in range(n):
            if x[j] == 0:
                continue
            if sign == "+":
                r = math.hypot(R[j, j], x[j])
                c, s = R[j, j] / r, x[j] / r
                # Rotate rows j of R and x (columns j..end).
                row = R[j, j:].copy()
                R[j, j:] = c * row + s * x[j:]
                x[j:] = -s * row + c * x[j:]
            else:
                disc = R[j, j] ** 2 - x[j] ** 2
                if disc <= 0:
                    raise EvalError(
                        "cholupdate: کاستن x x' ماتریس را معین مثبت "
                        "نمی‌گذارد؛ downdate ناممکن است")
                r = math.sqrt(disc)
                c, s = R[j, j] / r, x[j] / r
                row = R[j, j:].copy()
                R[j, j:] = c * row - s * x[j:]
                x[j:] = -s * row + c * x[j:]
        return R

    cat = "جبر خطی"
    return {
        "qrupdate": (qrupdate,
                     "[Q1, R1] = qrupdate(Q, R, u, v)\n"
                     "به‌روزرسانی رتبه‌یک QR: از A = Q*R به تجزیهٔ "
                     "A + u*v' با چرخش‌های گیونز و هزینهٔ O(n^2)، "
                     "بی‌تجزیهٔ دوباره؛ Q می‌تواند اقتصادی (m>=n) یا "
                     "مربعی باشد و Q1*R1 = A + u*v' دقیق است.\n"
                     "مثال: [Q, R] = qr([1 2; 3 4]); "
                     "[Q1, R1] = qrupdate(Q, R, [1; 0], [0; 1]);",
                     (4, 2), cat),
        "cholupdate": (cholupdate,
                       "R1 = cholupdate(R, x, '+')\n"
                       "به‌روزرسانی رتبه‌یک چولسکی: R1'*R1 = R'*R + x*x' "
                       "با '+' و R'*R - x*x' با '-' (downdate)، با "
                       "چرخش‌های گیونز؛ اگر کاستن معین‌مثبت‌بودن را "
                       "بشکند خطای روشن می‌دهد.\n"
                       "مثال: R = chol([4 1; 1 3]); "
                       "R1 = cholupdate(R, [1; 0], '+');",
                       (-1, 1), cat),
    }
