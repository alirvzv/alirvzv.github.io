"""Phase 274: condeig and subspace -- eigenvalue conditioning.

[V, D, s] = condeig(A) returns right eigenvectors V, eigenvalues on
diag(D), and condition numbers s_i = 1/|y_i^H x_i| for unit-norm
right/left eigenvectors x_i, y_i: a perturbation E moves eigenvalue
i by at most about s_i*||E||.  For a normal matrix every s_i is 1.
subspace(A, B) is the largest principal angle between the column
spaces, via orthonormal bases and the smallest singular value of
Qa^H Qb.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _matrix(v, fname, what, square=False):
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"{fname}: {what} ماتریس ناتهی است")
        if square and a.shape[0] != a.shape[1]:
            raise EvalError(f"{fname}: {what} باید مربعی باشد")
        a = np.asarray(a, dtype=complex) if np.iscomplexobj(a) \
            else np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{fname}: {what} نباید NaN یا Inf داشته باشد")
        return a

    def condeig(it, a):
        if len(a) != 1:
            raise EvalError(
                "condeig یک ورودی می‌خواهد: [V, D, s] = condeig(A)")
        A = _matrix(a[0], "condeig", "A", square=True)
        n = A.shape[0]
        from scipy import linalg
        try:
            w, vl, vr = linalg.eig(A, left=True, right=True)
        except Exception as exc:
            raise EvalError(f"condeig: تجزیه همگرا نشد ({exc})") from None
        s = np.zeros(n)
        V = np.zeros((n, n), dtype=complex)
        for i in range(n):
            x = vr[:, i].astype(complex)
            y = vl[:, i].astype(complex)
            nx, ny = np.linalg.norm(x), np.linalg.norm(y)
            if nx == 0 or ny == 0:
                raise EvalError("condeig: بردار ویژهٔ صفر برگشت")
            x, y = x / nx, y / ny
            V[:, i] = x
            denom = abs(np.vdot(y, x))
            s[i] = 1.0 / denom if denom > 0 else np.inf
        D = np.diag(w.astype(complex))
        if np.all(V.imag == 0) and np.all(D.imag == 0):
            V, D = V.real, D.real
        return H["multi_out"](it, [V, D, s.reshape(-1, 1)])

    def subspace(it, a):
        if len(a) != 2:
            raise EvalError(
                "subspace دو ورودی می‌خواهد: theta = subspace(A, B)")
        A = _matrix(a[0], "subspace", "A")
        B = _matrix(a[1], "subspace", "B")
        if A.shape[0] != B.shape[0]:
            raise EvalError(
                "subspace: A و B باید شمار سطر برابر داشته باشند")
        def basis(M, what):
            # Orthonormal basis of the column space (rank-revealing).
            U, sv, _ = np.linalg.svd(M, full_matrices=False)
            if sv.size == 0 or sv[0] == 0:
                raise EvalError(f"subspace: {what} ماتریس صفر است")
            rank = int(np.sum(sv > sv[0] * max(M.shape) * 1e-14))
            return U[:, :rank]
        Qa, Qb = basis(A, "A"), basis(B, "B")
        if Qa.shape[1] != Qb.shape[1]:
            # MATLAB compares the smaller space against the larger:
            # angle is 0 iff the smaller is contained in the larger.
            small, big = (Qa, Qb) if Qa.shape[1] < Qb.shape[1] \
                else (Qb, Qa)
            resid = small - big @ (big.conj().T @ small)
            theta = math.asin(min(1.0, np.linalg.norm(resid, 2)))
            return np.array([[theta]])
        sv = np.linalg.svd(Qa.conj().T @ Qb, compute_uv=False)
        # atan2(sin, cos): acos alone loses all precision near 0.
        resid = Qa - Qb @ (Qb.conj().T @ Qa)
        theta = math.atan2(float(np.linalg.norm(resid, 2)),
                           float(sv[-1]))
        return np.array([[theta]])

    cat = "جبر خطی"
    return {
        "condeig": (condeig,
                    "[V, D, s] = condeig(A)\n"
                    "بردارهای ویژهٔ راست V (نرم یک)، مقادیر ویژه روی قطر "
                    "D و عددهای شرط s_i = 1/|y_i'*x_i| با بردار ویژهٔ چپ "
                    "y_i؛ آشفتگی E مقدار ویژهٔ i را حداکثر حدود "
                    "s_i*||E|| جابه‌جا می‌کند و برای ماتریس نرمال همهٔ "
                    "s_i یک‌اند.\n"
                    "مثال: [V, D, s] = condeig([1 100; 0 2]);",
                    (1, 3), cat),
        "subspace": (subspace,
                     "theta = subspace(A, B)\n"
                     "بزرگ‌ترین زاویهٔ اصلی (رادیان، میان 0 و pi/2) میان "
                     "فضاهای ستونی A و B، از پایه‌های متعامد و کوچک‌ترین "
                     "مقدار تکین Qa'*Qb؛ صفر یعنی دو فضا یکی‌اند.\n"
                     "مثال: theta = subspace([1; 0], [1; 1]);",
                     (2, 1), cat),
    }
