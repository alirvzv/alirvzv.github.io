"""Phase 737: tensordecomp (CP-ALS and Tucker/HOSVD).

Third-order tensors.  'cp' fits a rank-R CANDECOMP/PARAFAC model by
alternating least squares from the HOSVD start, with factor columns
normalised and weights returned in info and as the superdiagonal
core, so T(i,j,k) ~= sum_r core(r,r,r) U1(i,r) U2(j,r) U3(k,r).
'tucker' is truncated HOSVD: T ~= core x1 U1 x2 U2 x3 U3 with
orthonormal factors and a full R x R x R core.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    text_of = H["text_of"]

    def num(v):
        return np.array([[float(v)]])

    def unfold(T, mode):
        return np.moveaxis(T, mode, 0).reshape(T.shape[mode], -1)

    def tensordecomp(it, a):
        if len(a) not in (2, 3):
            raise EvalError("tensordecomp دو یا سه ورودی می‌خواهد: "
                            "[U1, U2, U3, core, info] = tensordecomp(T, R, 'cp')")
        if text_of(a[0]) is not None:
            raise EvalError("tensordecomp: T تنسور عددی است، نه رشته")
        T = H["as_array"](a[0])
        if not isinstance(T, np.ndarray) or T.ndim != 3 or min(T.shape) < 1:
            raise EvalError("tensordecomp: T تنسور سه‌بعدی عددی است (cat(3,...) بسازید)")
        if np.iscomplexobj(T):
            if np.any(T.imag != 0):
                raise EvalError("tensordecomp: T باید حقیقی باشد")
            T = T.real
        T = T.astype(float)
        if not np.all(np.isfinite(T)):
            raise EvalError("tensordecomp: T باید متناهی باشد")
        if max(T.shape) > 500 or T.size > 2000000:
            raise EvalError("tensordecomp: تنسور بیش از اندازه بزرگ است")
        rv = H["scalar"](a[1])
        if rv != int(rv) or rv < 1 or rv > min(T.shape):
            raise EvalError("tensordecomp: R عدد صحیح میان 1 و کمینهٔ ابعاد T است")
        R = int(rv)
        method = "cp"
        if len(a) == 3:
            t = text_of(a[2])
            if t is None or t.strip().lower() not in ("cp", "tucker"):
                raise EvalError("tensordecomp: روش 'cp' یا 'tucker' است")
            method = t.strip().lower()
        tn = max(np.linalg.norm(T), 1e-300)
        # HOSVD factors (also the CP start).
        U = []
        for mode in range(3):
            Um, _, _ = np.linalg.svd(unfold(T, mode), full_matrices=False)
            U.append(Um[:, :R].copy())
        iters = 0
        if method == "tucker":
            core = np.einsum("ijk,ia,jb,kc->abc", T, U[0], U[1], U[2])
            recon = np.einsum("abc,ia,jb,kc->ijk", core, U[0], U[1], U[2])
            weights = np.linalg.norm(core.reshape(R, -1), axis=1)
        else:
            prev = np.inf
            for iters in range(1, 501):
                for mode in range(3):
                    others = [m for m in range(3) if m != mode]
                    # Khatri-Rao of the other factors, columns matched
                    # to the unfold ordering (last mode varies fastest
                    # after moveaxis, so build accordingly).
                    A, B = U[others[0]], U[others[1]]
                    KR = (A[:, None, :] * B[None, :, :]).reshape(-1, R)
                    # unfold(T,mode) columns order: remaining axes in
                    # original order, last fastest; KR above follows
                    # others[0] major, others[1] minor: same order.
                    gram = (A.T @ A) * (B.T @ B)
                    rhs = unfold(T, mode) @ KR
                    try:
                        sol = np.linalg.solve(gram + 1e-12 * np.eye(R), rhs.T).T
                    except np.linalg.LinAlgError:
                        sol = rhs @ np.linalg.pinv(gram)
                    nrm = np.linalg.norm(sol, axis=0)
                    nrm[nrm == 0] = 1.0
                    U[mode] = sol / nrm
                    weights = nrm
                core = np.zeros((R, R, R))
                for r in range(R):
                    core[r, r, r] = weights[r]
                recon = np.einsum("r,ir,jr,kr->ijk", weights,
                                   U[0], U[1], U[2])
                rel = float(np.linalg.norm(T - recon) / tn)
                if abs(prev - rel) < 1e-12 or rel < 1e-13:
                    break
                prev = rel
        rel = float(np.linalg.norm(T - recon) / tn)
        fields = ["relError", "iterations", "method", "weights"]
        row = {
            "relError": num(rel),
            "iterations": num(iters),
            "method": method,
            "weights": np.asarray(weights, dtype=float).reshape(1, -1),
        }
        return multi_out(it, [U[0], U[1], U[2], core,
                              StructArray(fields, [[row]])])

    return {"tensordecomp": (
        tensordecomp,
        "[U1, U2, U3, core, info] = tensordecomp(T, R, method)\n"
        "تجزیهٔ تنسور سه‌بعدی: روش 'cp' مدل رتبهٔ R کاندکمپ/پارافک را با "
        "کمترین مربعات متناوب از آغاز HOSVD برازش می‌کند و وزن‌ها روی قطر "
        "اصلی core می‌نشینند؛ روش 'tucker' همان HOSVD بریده است با عامل‌های "
        "متعامد و هستهٔ کامل R در R در R. info خطای نسبی بازسازی را دارد.\n"
        "مثال: T = cat(3, [1 2; 2 4], [2 4; 4 8]); "
        "[U1, U2, U3, core, info] = tensordecomp(T, 1, 'cp')",
        (-1, 5), "پردازش سیگنال و تصویر")}
