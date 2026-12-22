"""Phase 433: structured singular value mu analysis / D-scaling.

musyn(M, blk) computes bounds on the structured singular value
mu_Delta(M) for complex full blocks of sizes blk (a size-1 block is
a complex scalar uncertainty).  The upper bound is the D-scaling
bound  min_D sigma_max(D M D^-1)  over block-scalar positive D,
minimized over log-scalings with Nelder-Mead from several starts
(the D step of DK iteration; exact for one, two or three blocks).
The lower bound maximizes rho(Delta M) over structured unitary
Delta = diag(e^{i theta_j} I) by multi-start phase search, a valid
lower bound since every such Delta is admissible.  Returns
[ub, lb, info] with the optimal scaling in info.D.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def musyn(it, a):
        if len(a) != 2:
            raise EvalError("musyn دو ورودی می‌خواهد: [ub, lb, info] = "
                            "musyn(M, blk)")
        try:
            M = np.asarray(H["as_array"](a[0]), dtype=complex)
            blk_raw = np.asarray(H["as_array"](a[1]), dtype=float)
        except Exception:
            raise EvalError("musyn: M و blk باید عددی باشند") from None
        if M.ndim != 2 or M.shape[0] != M.shape[1] or M.size == 0 or \
                not np.all(np.isfinite(M)):
            raise EvalError("musyn: M باید ماتریس مربعی متناهی باشد")
        n = M.shape[0]
        if blk_raw.size == 0 or min(blk_raw.shape) != 1 or \
                np.any(blk_raw < 1) or \
                np.any(blk_raw != np.round(blk_raw)):
            raise EvalError("musyn: blk بردار اندازهٔ بلوک‌هاست")
        blk = [int(v) for v in blk_raw.ravel()]
        if sum(blk) != n:
            raise EvalError(f"musyn: مجموع blk باید {n} باشد")
        nb = len(blk)
        owner = np.repeat(np.arange(nb), blk)

        from scipy.optimize import minimize

        def sigma_scaled(logd):
            d = np.exp(logd[owner])
            S = M * (d[:, None] / d[None, :])
            return np.linalg.svd(S, compute_uv=False)[0]

        if nb == 1:
            ub = float(np.linalg.svd(M, compute_uv=False)[0])
            logd = np.zeros(1)
            lb = ub
            phases = np.zeros(1)
        else:
            best = None
            starts = [np.zeros(nb - 1)]
            rng = np.random.default_rng(431)
            for _ in range(6):
                starts.append(rng.normal(0, 1.5, nb - 1))
            for s0 in starts:
                r = minimize(lambda v: sigma_scaled(
                    np.concatenate([v, [0.0]])), s0,
                    method="Nelder-Mead",
                    options={"maxiter": 4000, "xatol": 1e-10,
                             "fatol": 1e-12})
                if best is None or r.fun < best.fun:
                    best = r
            logd = np.concatenate([best.x, [0.0]])
            logd = logd - np.mean(logd)
            ub = float(sigma_scaled(logd))

            def neg_rho(theta):
                ph = np.exp(1j * theta[owner])
                Dm = M * ph[:, None]
                return -np.max(np.abs(np.linalg.eigvals(Dm)))

            best_lb = None
            starts = [np.zeros(nb - 1)]
            for _ in range(24):
                starts.append(rng.uniform(-np.pi, np.pi, nb - 1))
            for s0 in starts:
                r = minimize(lambda v: neg_rho(
                    np.concatenate([v, [0.0]])), s0,
                    method="Nelder-Mead",
                    options={"maxiter": 2000, "xatol": 1e-10,
                             "fatol": 1e-12})
                if best_lb is None or r.fun < best_lb.fun:
                    best_lb = r
            lb = float(-best_lb.fun)
            phases = np.concatenate([best_lb.x, [0.0]])
            lb = min(lb, ub)
        d = np.exp(logd[owner])
        fields = ["D", "d", "phases", "gap", "nBlocks"]
        row = {"D": np.diag(d), "d": np.exp(logd).reshape(1, -1),
               "phases": phases.reshape(1, -1),
               "gap": np.array([[ub - lb]]),
               "nBlocks": np.array([[float(nb)]])}
        info = StructArray(fields, [[row]])
        return multi_out(it, [np.array([[ub]]), np.array([[lb]]), info])

    return {"musyn": (
        musyn,
        "[ub, lb, info] = musyn(M, blk)\n"
        "کران‌های مقدار تکین ساخت‌یافتهٔ mu برای بلوک‌های مختلط کامل با "
        "اندازه‌های blk: کران بالا از مقیاس‌بندی D (گام D در تکرار DK، "
        "برای تا سه بلوک دقیق) و کران پایین از بیشینهٔ شعاع طیفی روی "
        "Delta ساخت‌یافتهٔ یکانی؛ مقیاس بهینه در info.D است و شکاف دو "
        "کران در info.gap.\n"
        "مثال: [ub, lb, info] = musyn([0 2; 0.5 0], [1 1])",
        (2, 3), "کنترل و سیستم")}
