"""Phase 276: gsvd -- generalized singular value decomposition.

[U, V, X, C, S] = gsvd(A, B) with A m-by-n and B p-by-n gives
    A X = U C,  B X = V S,  C'C + S'S = I,
U, V orthogonal/unitary, X nonsingular, C and S diagonal-block with
nonnegative entries c_i, s_i, c_i^2 + s_i^2 = 1; the generalized
singular values are c_i/s_i.  Method: thin QR of the stacked matrix
[A; B] = Q R, then the CS decomposition of the two blocks of Q by
SVD, with X = R^{-1} W.  This needs [A; B] of full column rank --
the case that matters for regularized least squares -- and says so
with a Persian error otherwise, instead of returning garbage.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _matrix(v, what):
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"gsvd: {what} ماتریس ناتهی است")
        a = np.asarray(a, dtype=complex) if np.iscomplexobj(a) \
            else np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"gsvd: {what} نباید NaN یا Inf داشته باشد")
        return a

    def _complete(cols, m):
        """Orthonormal basis of R^m/C^m starting with cols exactly
        (cols already orthonormal), extended by Gram-Schmidt on the
        identity basis.  Preserving cols verbatim matters: a QR of
        [cols, I] may flip signs and break A X = U C."""
        basis = [cols[:, j].copy() for j in range(cols.shape[1])]
        for j in range(m):
            if len(basis) >= m:
                break
            v = np.eye(m, dtype=cols.dtype)[:, j].copy()
            for q in basis:
                v = v - q * np.vdot(q, v)
            nv = np.linalg.norm(v)
            if nv > 1e-10:
                basis.append(v / nv)
        return np.column_stack(basis) if basis \
            else np.zeros((m, 0), dtype=cols.dtype)

    def gsvd(it, a):
        if len(a) != 2:
            raise EvalError(
                "gsvd دو ورودی می‌خواهد: [U, V, X, C, S] = gsvd(A, B)")
        A = _matrix(a[0], "A")
        B = _matrix(a[1], "B")
        if A.shape[1] != B.shape[1]:
            raise EvalError(
                "gsvd: A و B باید شمار ستون برابر داشته باشند")
        m, n = A.shape
        p = B.shape[0]
        K = np.vstack([A, B])
        if K.shape[0] < n:
            raise EvalError(
                "gsvd: [A; B] سطر کمتر از ستون دارد و رتبهٔ ستونی "
                "کامل نمی‌شود")
        Q, R = np.linalg.qr(K, mode="reduced")
        if np.min(np.abs(np.diag(R))) <= \
                1e-14 * max(1.0, np.max(np.abs(np.diag(R)))):
            raise EvalError(
                "gsvd: [A; B] رتبهٔ ستونی کامل ندارد؛ این پیاده‌سازی "
                "حالت منظم (رتبهٔ کامل) را حل می‌کند")
        Q1, Q2 = Q[:m], Q[m:]
        # CS decomposition: SVD of Q1 = U diag(c) W^H; then columns of
        # Q2 W are orthogonal with norms s_i = sqrt(1 - c_i^2).
        U0, c, Wh = np.linalg.svd(Q1, full_matrices=False)
        W = Wh.conj().T
        if W.shape[1] < n:
            # m < n: pad W with an orthonormal complement; those
            # directions have c = 0, s = 1.
            W = _complete(W, n)
            c = np.concatenate([c, np.zeros(n - len(c))])
            U0 = _complete(U0, m) if m else U0
        Q2W = Q2 @ W
        s = np.linalg.norm(Q2W, axis=0)
        s = np.clip(s, 0.0, 1.0)
        # Renormalize the pair (c, s) onto the unit circle exactly.
        norm = np.hypot(c, s)
        norm[norm == 0] = 1.0
        c, s = c / norm, s / norm
        # V columns: Q2W/s where s > 0; the remaining slots (s == 0
        # directions and columns past n) are an orthonormal
        # completion that keeps the known columns in place.
        known = s > 1e-14
        V = np.zeros((p, p), dtype=K.dtype)
        placed = []
        for j in range(min(p, n)):
            if known[j]:
                V[:, j] = Q2W[:, j] / s[j]
                placed.append(V[:, j].copy())
        rest = _complete(
            np.column_stack(placed) if placed
            else np.zeros((p, 0), dtype=K.dtype), p)
        extra = [rest[:, j] for j in range(len(placed), p)]
        slots = [j for j in range(p)
                 if j >= n or not known[j]]
        for slot, col in zip(slots, extra):
            V[:, slot] = col
        if np.any(np.linalg.norm(V, axis=0) == 0):
            raise EvalError("gsvd: تکمیل پایهٔ V ناتمام ماند")
        U = _complete(U0, m) if m else np.zeros((0, 0))
        # If m > n, U0 already has n columns; completion appends the
        # rest, so U[:, :n] may differ from U0 only past column n.
        C = np.zeros((m, n), dtype=float)
        S = np.zeros((p, n), dtype=float)
        for i in range(min(m, n)):
            C[i, i] = c[i]
        for i in range(min(p, n)):
            S[i, i] = s[i]
        X = np.linalg.solve(R, W)
        # Guard the defining identities before returning anything.
        if not (np.allclose(A @ X, U @ C, atol=1e-9, rtol=1e-9)
                and np.allclose(B @ X, V @ S, atol=1e-9, rtol=1e-9)):
            raise EvalError(
                "gsvd: بازسازی A*X = U*C و B*X = V*S ناسازگار شد")
        if not np.iscomplexobj(K):
            U, V, X = U.real, V.real, X.real
        return H["multi_out"](it, [U, V, X, C, S])

    return {"gsvd": (
        gsvd,
        "[U, V, X, C, S] = gsvd(A, B)\n"
        "تجزیهٔ مقدار تکین تعمیم‌یافته: A*X = U*C و B*X = V*S با U و V "
        "متعامد، X نامتکین و C'*C + S'*S = I؛ مقادیر تکین تعمیم‌یافته "
        "نسبت‌های diag(C)./diag(S) اند. شرط: [A; B] رتبهٔ ستونی کامل "
        "داشته باشد (حالت منظمِ کمترین مربعات منظم‌سازی‌شده).\n"
        "مثال: [U, V, X, C, S] = gsvd([3 0; 0 1], eye(2));",
        (2, 5), "جبر خطی")}
