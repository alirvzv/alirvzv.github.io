"""Phase 279: symrcm and bandwidth -- sparse reordering.

p = symrcm(A) is the reverse Cuthill-McKee permutation of the
symmetric pattern of A (scipy.sparse.csgraph), reducing the profile /
bandwidth of A(p, p) before a Cholesky factorization.  The result is
a 1-based row vector, ready for A(p, p).  bandwidth(A) returns the
max bandwidth, or [lower, upper] with two outputs.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _matrix(v, fname):
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"{fname}: ماتریس ناتهی لازم است")
        if np.iscomplexobj(a):
            a = np.abs(a)
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{fname}: ماتریس نباید NaN یا Inf داشته باشد")
        return a

    def symrcm(it, a):
        if len(a) != 1:
            raise EvalError("symrcm یک ورودی می‌خواهد: p = symrcm(A)")
        A = _matrix(a[0], "symrcm")
        if A.shape[0] != A.shape[1]:
            raise EvalError("symrcm: A باید مربعی باشد")
        from scipy import sparse
        from scipy.sparse.csgraph import reverse_cuthill_mckee
        pattern = sparse.csr_matrix((A != 0) | (A.T != 0))
        # Diagonal entries do not affect the ordering; RCM on a
        # pattern with a full diagonal is the same graph.
        perm = reverse_cuthill_mckee(pattern, symmetric_mode=True)
        return (np.asarray(perm, dtype=float) + 1).reshape(1, -1)

    def bandwidth(it, a):
        if len(a) != 1:
            raise EvalError(
                "bandwidth یک ورودی می‌خواهد: "
                "[lower, upper] = bandwidth(A)")
        A = _matrix(a[0], "bandwidth")
        ii, jj = np.nonzero(A)
        if ii.size == 0:
            lower = upper = 0
        else:
            lower = int(np.max(ii - jj))
            upper = int(np.max(jj - ii))
            lower, upper = max(lower, 0), max(upper, 0)
        requested = it._nout_stack[-1] if getattr(
            it, "_nout_stack", None) else 1
        if requested <= 1:
            return np.array([[float(max(lower, upper))]])
        return H["multi_out"](it, [
            np.array([[float(lower)]]),
            np.array([[float(upper)]])])

    cat = "جبر خطی"
    return {
        "symrcm": (symrcm,
                   "p = symrcm(A)\n"
                   "جایگشت کات‌هیل-مک‌کی معکوس روی الگوی متقارن A برای "
                   "کاهش پهنای باند و پرشدگی تجزیهٔ چولسکی A(p,p)؛ p "
                   "بردار سطری با اندیس از ۱ است.\n"
                   "مثال: p = symrcm([1 0 1; 0 1 0; 1 0 1]);",
                   (1, 1), cat),
        "bandwidth": (bandwidth,
                      "[lower, upper] = bandwidth(A)\n"
                      "پهنای باند پایین و بالای A: بیشینهٔ i-j و j-i روی "
                      "درایه‌های ناصفر؛ با یک خروجی، بیشینهٔ آن دو است.\n"
                      "مثال: [lo, up] = bandwidth([1 2 0; 0 1 3; 4 0 1]);",
                      (1, 2), cat),
    }
