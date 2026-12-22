"""Phase 434: linear matrix inequality solver (lmi).

lmi(F0, F1, ..., Fk) finds x minimizing t subject to

    F(x) = F0 + x1 F1 + ... + xk Fk  <=  t I      (symmetric Fi)

so t < 0 certifies the strict LMI F(x) < 0.  Solved by Kelley's
cutting-plane method: lambda_max(F(x)) is convex, each iterate adds
the linear cut  t >= v' F(x) v  for a top eigenvector v, and the
master problem is an LP (scipy.optimize.linprog, HiGHS).  This is
the standard eigenvalue-optimization form behind Lyapunov,
bounded-real and H-infinity LMIs once the matrix variables are
parametrized by their free entries.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def lmi(it, a):
        if len(a) < 2:
            raise EvalError("lmi دست‌کم دو ورودی می‌خواهد: [x, t, info] "
                            "= lmi(F0, F1, ...)")
        Fs = []
        for i, v in enumerate(a):
            try:
                F = np.asarray(H["as_array"](v), dtype=float)
            except Exception:
                raise EvalError(f"lmi: F{i} باید ماتریس عددی باشد") \
                    from None
            if F.ndim != 2 or F.shape[0] != F.shape[1] or \
                    F.size == 0 or not np.all(np.isfinite(F)):
                raise EvalError(f"lmi: F{i} باید مربعی و متناهی باشد")
            if np.max(np.abs(F - F.T)) > 1e-9 * (1 + np.max(np.abs(F))):
                raise EvalError(f"lmi: F{i} باید متقارن باشد")
            Fs.append((F + F.T) / 2)
        n = Fs[0].shape[0]
        if any(F.shape[0] != n for F in Fs):
            raise EvalError("lmi: همهٔ Fiها باید هم‌اندازه باشند")
        k = len(Fs) - 1
        if k > 60 or n > 60:
            raise EvalError("lmi: حداکثر ۶۰ متغیر و اندازهٔ ۶۰")
        F0, Fi = Fs[0], Fs[1:]

        from scipy.optimize import linprog

        def F_of(x):
            F = F0.copy()
            for j in range(k):
                F = F + x[j] * Fi[j]
            return F

        # Master LP variables [x, t]; cuts t >= c0 + c' x.
        cuts_c, cuts_0 = [], []
        bound = 1e4
        x = np.zeros(k)
        t_best, x_best = np.inf, x.copy()
        lower = -np.inf
        iters = 0
        for iters in range(1, 2001):
            F = F_of(x)
            w, V = np.linalg.eigh(F)
            lam = w[-1]
            if lam < t_best:
                t_best, x_best = lam, x.copy()
            # Add cuts for every eigenvector near the top eigenvalue
            # (multiplicity is where single-cut Kelley stalls).
            for idx in range(n):
                if w[idx] >= lam - 1e-7 * (1 + abs(lam)):
                    v = V[:, idx]
                    cuts_0.append(float(v @ F0 @ v))
                    cuts_c.append([float(v @ Fj @ v) for Fj in Fi])
            A_ub = np.array([c + [-1.0] for c in cuts_c])
            b_ub = -np.array(cuts_0)
            res = linprog(c=np.concatenate([np.zeros(k), [1.0]]),
                          A_ub=A_ub, b_ub=b_ub,
                          bounds=[(-bound, bound)] * k + [(None, None)],
                          method="highs")
            if not res.success:
                raise EvalError("lmi: مسئلهٔ اصلی LP حل نشد")
            lower = float(res.fun)
            x_new = res.x[:k]
            if t_best - lower < 1e-9 * (1 + abs(t_best)):
                x = x_new
                break
            if np.max(np.abs(x_new - x)) < 1e-12:
                x = x_new
                break
            x = x_new
        F = F_of(x_best)
        t = float(np.max(np.linalg.eigvalsh(F)))
        fields = ["feasible", "iterations", "lowerBound", "F", "margin"]
        row = {"feasible": H["logical_scalar"](t < 0),
               "iterations": np.array([[float(iters)]]),
               "lowerBound": np.array([[lower]]),
               "F": F,
               "margin": np.array([[-t]])}
        info = StructArray(fields, [[row]])
        return multi_out(it, [x_best.reshape(-1, 1),
                              np.array([[t]]), info])

    return {"lmi": (
        lmi,
        "[x, t, info] = lmi(F0, F1, ..., Fk)\n"
        "نامساوی ماتریسی خطی F0 + x1 F1 + ... + xk Fk < 0 را با کمینهٔ "
        "t در F(x) <= tI حل می‌کند (روش صفحهٔ برش کلی روی بزرگ‌ترین "
        "مقدار ویژه)؛ t منفی شدنی‌بودن را گواهی می‌کند و info.feasible "
        "و ماتریس نهایی info.F را می‌دهد. متغیر ماتریسی با پارامتری‌کردن "
        "درایه‌های آزادش وارد می‌شود.\n"
        "مثال: [x, t, info] = lmi([-1 0; 0 -1], [1 0; 0 -1])",
        (-1, 3), "کنترل و سیستم")}
