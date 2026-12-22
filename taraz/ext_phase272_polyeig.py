"""Phase 272: polyeig -- polynomial eigenvalue problem.

[X, e] = polyeig(A0, A1, ..., Ak) solves
    (e^k Ak + ... + e A1 + A0) x = 0
by the first companion linearization, reduced to a generalized
eigenvalue problem and solved with QZ (scipy.linalg.eig).  Infinite
eigenvalues (singular Ak) are reported as Inf, as in MATLAB.
Eigenvectors are normalized to unit 2-norm.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _matrix(v, idx):
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.shape[0] != a.shape[1] or a.size == 0:
            raise EvalError(
                f"polyeig: A{idx} باید ماتریس مربعی ناتهی باشد")
        a = np.asarray(a, dtype=complex) if np.iscomplexobj(a) \
            else np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"polyeig: A{idx} نباید NaN یا Inf داشته باشد")
        return a

    def polyeig(it, a):
        if len(a) < 2:
            raise EvalError(
                "polyeig دست‌کم دو ورودی می‌خواهد: "
                "[X, e] = polyeig(A0, A1, A2)")
        mats = [_matrix(v, i) for i, v in enumerate(a)]
        n = mats[0].shape[0]
        if any(m.shape != (n, n) for m in mats):
            raise EvalError(
                "polyeig: همهٔ ضرایب باید مربعی و هم‌اندازه باشند")
        k = len(mats) - 1
        # Trim exactly-zero leading coefficients (degree drop).
        while k > 0 and not np.any(mats[k]):
            mats.pop()
            k -= 1
        if k == 0:
            raise EvalError(
                "polyeig: درجهٔ چندجمله‌ای صفر است؛ دست‌کم یکی از "
                "A1..Ak ناصفر باشد")
        if not np.any(mats[0]) and k == 1:
            raise EvalError("polyeig: A0 و A1 هر دو صفرند؛ هر عددی "
                            "مقدار ویژه است")
        from scipy import linalg
        # Companion linearization C1 z = e C0 z, z = [x; e x; ...].
        m = k * n
        dtype = complex if any(np.iscomplexobj(x) for x in mats) \
            else float
        C1 = np.zeros((m, m), dtype=dtype)
        C0 = np.zeros((m, m), dtype=dtype)
        C1[:n, :] = np.hstack([-mats[i] for i in range(k)])
        C0[:n, (k - 1) * n:] = mats[k]
        for i in range(1, k):
            # z_i = e * z_{i-1}  (blocks are x, e x, e^2 x, ...)
            C1[i * n:(i + 1) * n, i * n:(i + 1) * n] = np.eye(n)
            C0[i * n:(i + 1) * n, (i - 1) * n:i * n] = np.eye(n)
        try:
            w, vr = linalg.eig(C1, C0)
        except Exception as exc:
            raise EvalError(
                f"polyeig: حل QZ همگرا نشد ({exc})") from None
        # Eigenvectors: first n rows; for infinite eigenvalues the
        # meaningful block is the last one, so fall back to the
        # largest-norm block of the linearization vector.
        X = np.zeros((n, m), dtype=complex)
        for j in range(m):
            blocks = [vr[i * n:(i + 1) * n, j] for i in range(k)]
            norms = [np.linalg.norm(b) for b in blocks]
            pick = 0 if norms[0] >= 1e-12 * max(norms) \
                else int(np.argmax(norms))
            x = blocks[pick].astype(complex)
            nx = np.linalg.norm(x)
            X[:, j] = x / nx if nx > 0 else x
        e = np.asarray(w, dtype=complex).reshape(-1, 1)
        if not np.iscomplexobj(e) or np.all(e.imag == 0):
            e_out = e.real if np.all(np.isfinite(e)) else e
        else:
            e_out = e
        if np.all(X.imag == 0):
            X = X.real
        # MATLAB order: finite eigenvalues first is not guaranteed;
        # keep QZ order but move Inf/NaN to the end for readability.
        bad = ~np.isfinite(e.ravel())
        if np.any(bad) and not np.all(bad):
            order = np.concatenate([np.where(~bad)[0],
                                    np.where(bad)[0]])
            e_out = e_out[order]
            X = X[:, order]
        return H["multi_out"](it, [X, e_out])

    return {"polyeig": (
        polyeig,
        "[X, e] = polyeig(A0, A1, ..., Ak)\n"
        "مسئلهٔ مقدار ویژهٔ چندجمله‌ای (e^k*Ak + ... + e*A1 + A0)*x = 0 "
        "را با خطی‌سازی همدم و QZ حل می‌کند؛ ستون‌های X بردارهای ویژهٔ "
        "نرم‌یک و e مقادیر ویژه‌اند (k*n تا، با Inf برای Ak تکین). "
        "حالت k=1 همان مسئلهٔ تعمیم‌یافتهٔ A0 + e*A1 است.\n"
        "مثال: [X, e] = polyeig([2 0; 0 3], eye(2), eye(2));",
        (-1, 2), "جبر خطی")}
