"""Phase 507: Markov fluid queue, finite buffer (fluidqueue).

A continuous-time Markov chain with generator Q drives a fluid
level whose drift in state i is r(i) (positive: filling, negative:
draining), reflected in [0,B] with atoms at the boundaries.  The
stationary density satisfies pi'(x) = pi(x) Q diag(1/r); it is
obtained exactly (no level discretisation) from the matrix
exponential pi(x) = pi(0) expm(M x) plus the boundary atom balance
equations, with the dependent equation replaced by normalisation.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"fluidqueue: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"fluidqueue: {what} باید ماتریس ناتهی حقیقی باشد")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"fluidqueue: {what} نباید NaN یا Inf داشته باشد")
        return a

    def fluidqueue(it, a):
        if len(a) != 3:
            raise EvalError(
                "fluidqueue سه ورودی می‌خواهد: "
                "[summary, table, density] = fluidqueue(Q, r, B)")
        q = _mat(a[0], "Q (مولد زنجیرهٔ مارکوف)")
        r_mat = _mat(a[1], "r (نرخ رانش سیال در هر حالت)")
        b_mat = _mat(a[2], "B (گنجایش بافر)")
        if q.shape[0] != q.shape[1]:
            raise EvalError("fluidqueue: Q باید مربعی باشد")
        n = q.shape[0]
        if n > 12:
            raise EvalError("fluidqueue: شمار حالت‌ها حداکثر 12 است")
        if min(r_mat.shape) != 1 or r_mat.size != n:
            raise EvalError("fluidqueue: r برداری هم‌اندازهٔ Q است")
        r = r_mat.ravel()
        if b_mat.size != 1 or b_mat[0, 0] <= 0:
            raise EvalError("fluidqueue: B گنجایش مثبت بافر است")
        buf = float(b_mat[0, 0])
        off = q - np.diag(np.diag(q))
        if np.any(off < -1e-12) or np.any(np.diag(q) >= 0):
            raise EvalError(
                "fluidqueue: Q مولد است: درایه‌های بیرون قطر نامنفی و "
                "قطر منفی")
        if not np.allclose(q.sum(axis=1), 0.0, atol=1e-8):
            raise EvalError("fluidqueue: مجموع هر سطر Q باید صفر باشد")
        if np.any(r == 0):
            raise EvalError(
                "fluidqueue: رانش صفر مجاز نیست؛ حالت با رانش صفر را "
                "با حالت‌های همسایه ادغام کنید")
        # Stationary law of the driving chain (for checks/reporting).
        a_stat = q.T.copy()
        a_stat[-1, :] = 1.0
        rhs = np.zeros(n)
        rhs[-1] = 1.0
        try:
            p_state = np.linalg.solve(a_stat, rhs)
        except np.linalg.LinAlgError:
            raise EvalError(
                "fluidqueue: زنجیرهٔ راننده توزیع پایای یکتا ندارد؛ "
                "Q باید تحویل‌ناپذیر باشد") from None
        if np.any(p_state < -1e-9):
            raise EvalError("fluidqueue: زنجیرهٔ راننده تحویل‌پذیر است")
        p_state = np.maximum(p_state, 0.0)
        p_state /= p_state.sum()
        pos = np.flatnonzero(r > 0)
        neg = np.flatnonzero(r < 0)
        if pos.size == 0 or neg.size == 0:
            # Trivial reflection: always empty or always full.
            full = pos.size == n
            mean_level = buf if full else 0.0
            overflow = float(np.sum(p_state[pos] * r[pos])) if full else 0.0
            table = np.column_stack([
                r, p_state, np.where(r < 0, p_state, 0.0) if not full
                else np.zeros(n),
                np.where(r > 0, p_state, 0.0) if full else np.zeros(n),
                np.zeros(n), np.zeros(n)])
            density = np.column_stack([
                np.linspace(0, buf, 21), np.zeros(21),
                np.zeros(21) if full else np.ones(21)])
            summary = _summary(H, np, mean_level, 0.0 if full else 1.0,
                               1.0 if full else 0.0, overflow,
                               float(p_state @ r), buf)
            return H["multi_out"](it, [summary, table, density])

        from scipy.linalg import expm
        m_mat = q @ np.diag(1.0 / r)
        # Augmented exponentials give expm(M B), J=int expm, and
        # K=int x expm(x) dx = B*J - (double-integral block).
        aug = np.zeros((3 * n, 3 * n))
        aug[:n, :n] = m_mat
        aug[:n, n:2 * n] = np.eye(n)
        aug[n:2 * n, 2 * n:] = np.eye(n)
        try:
            e_aug = expm(aug * buf)
        except Exception:
            raise EvalError(
                "fluidqueue: نمایی ماتریسی ناموفق بود؛ نرخ‌ها یا B را "
                "مقیاس کنید") from None
        if not np.all(np.isfinite(e_aug)):
            raise EvalError(
                "fluidqueue: نمایی ماتریسی سرریز کرد؛ B نسبت به نرخ‌ها "
                "بزرگ است")
        e_b = e_aug[:n, :n]
        j_int = e_aug[:n, n:2 * n]
        k_int = buf * j_int - e_aug[:n, 2 * n:]
        # Unknowns u = [pi(0) (n), atoms at 0 (neg), atoms at B (pos)].
        n_unk = n + neg.size + pos.size
        rows = []
        # Boundary at 0.
        for i in range(n):
            row = np.zeros(n_unk)
            if r[i] < 0:
                row[i] = -r[i]
                for jj, j in enumerate(neg):
                    row[n + jj] = q[j, i]
            else:
                row[i] = r[i]
                for jj, j in enumerate(neg):
                    row[n + jj] = -q[j, i]
            rows.append(row)
        # Boundary at B, pi(B) = pi(0) e_b.
        for i in range(n):
            row = np.zeros(n_unk)
            if r[i] > 0:
                row[:n] = r[i] * e_b[:, i]
                for jj, j in enumerate(pos):
                    row[n + neg.size + jj] = q[j, i]
            else:
                row[:n] = -r[i] * e_b[:, i]
                for jj, j in enumerate(pos):
                    row[n + neg.size + jj] = -q[j, i]
            rows.append(row)
        boundary = np.asarray(rows)
        norm_row = np.zeros(n_unk)
        norm_row[:n] = j_int @ np.ones(n)
        norm_row[n:] = 1.0
        # One boundary equation is dependent; try dropping each and
        # keep the solution with the smallest full residual and no
        # significant negativity.
        best = None
        for drop in range(2 * n):
            keep = [i for i in range(2 * n) if i != drop]
            mat = np.vstack([boundary[keep], norm_row])
            rhs_v = np.zeros(n_unk)
            rhs_v[-1] = 1.0
            try:
                u = np.linalg.solve(mat, rhs_v)
            except np.linalg.LinAlgError:
                continue
            if not np.all(np.isfinite(u)):
                continue
            residual = float(np.max(np.abs(boundary @ u)))
            negativity = float(max(0.0, -np.min(u)))
            score = residual + 100.0 * negativity
            if best is None or score < best[0]:
                best = (score, u, residual)
        if best is None or best[2] > 1e-6:
            raise EvalError(
                "fluidqueue: معادلات مرزی حل سازگار ندادند؛ Q و r و B "
                "را بررسی کنید")
        u = np.maximum(best[1], 0.0)
        pi0 = u[:n]
        atoms0 = np.zeros(n)
        atoms0[neg] = u[n:n + neg.size]
        atoms_b = np.zeros(n)
        atoms_b[pos] = u[n + neg.size:]
        pi_b = pi0 @ e_b
        state_prob = atoms0 + atoms_b + pi0 @ j_int
        mean_level = float(pi0 @ k_int @ np.ones(n)
                           + buf * atoms_b.sum())
        overflow = float(np.sum(r[pos] * atoms_b[pos]))
        table = np.column_stack([r, state_prob, atoms0, atoms_b,
                                 pi0, pi_b])
        xs = np.linspace(0.0, buf, 21)
        dens = np.zeros(21)
        cdf = np.zeros(21)
        for idx, x in enumerate(xs):
            if x == 0:
                dens[idx] = pi0.sum()
                cdf[idx] = atoms0.sum()
                continue
            aug_x = np.zeros((2 * n, 2 * n))
            aug_x[:n, :n] = m_mat
            aug_x[:n, n:] = np.eye(n)
            e_x = expm(aug_x * x)
            dens[idx] = float(pi0 @ e_x[:n, :n] @ np.ones(n))
            cdf[idx] = float(atoms0.sum()
                             + pi0 @ e_x[:n, n:] @ np.ones(n))
        cdf[-1] = 1.0 - atoms_b.sum()
        density = np.column_stack([xs, dens, cdf])
        summary = _summary(H, np, mean_level, float(atoms0.sum()),
                           float(atoms_b.sum()), overflow,
                           float(p_state @ r), buf)
        return H["multi_out"](it, [summary, table, density])

    def _summary(H, np, mean_level, p_empty, p_full, overflow,
                 mean_drift, buf):
        fields = ["meanLevel", "probEmpty", "probFull", "overflowRate",
                  "meanDrift", "buffer"]
        vals = [mean_level, p_empty, p_full, overflow, mean_drift, buf]
        return H["StructArray"](
            fields, [[{f: np.array([[v]]) for f, v in zip(fields, vals)}]])

    help_text = (
        "[summary, table, density] = fluidqueue(Q, r, B)\n"
        "صف سیال مارکوفی با بافر متناهی B: زنجیره‌ای با مولد Q سطح "
        "سیال را می‌راند و رانش حالت i برابر r(i) است (مثبت پرشدن، "
        "منفی تخلیه) با بازتاب در صفر و B و اتم احتمال در دو مرز. "
        "چگالی پایا دقیق و بی‌گسسته‌سازی از pi(x)=pi(0)expm(Mx) با "
        "M=Q*diag(1./r) و معادلات تعادل اتم‌های مرزی به دست می‌آید. "
        "summary میانگین سطح، احتمال خالی و پر بودن و نرخ سرریز "
        "(سیال ازدست‌رفته در واحد زمان) را دارد؛ table ستون‌های "
        "[رانش، احتمال حالت، اتم صفر، اتم B، چگالی در صفر، چگالی در "
        "B] و density ستون‌های [x، چگالی کل، تابع توزیع] روی شبکهٔ "
        "21 نقطه‌ای است.\n"
        "مثال: [s, t] = fluidqueue([-3 3; 1 -1], [2 -1], 5)")
    return {"fluidqueue": (fluidqueue, help_text, (-1, 3),
                           "جعبه‌ابزار مهندسی صنایع")}
