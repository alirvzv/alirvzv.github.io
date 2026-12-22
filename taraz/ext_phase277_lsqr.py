"""Phase 277: lsqr -- Paige-Saunders iterative least squares.

[x, flag, relres, iter, resvec] = lsqr(A, b, tol, maxit, M1, M2, x0, damp)
solves min ||A x - b|| (plus damp^2 ||x||^2 when damp > 0) by
Golub-Kahan bidiagonalization, never forming A'A.  A may be a matrix
or a function handle computing A*x and A'*y via a second argument
('notransp'/'transp'), as in MATLAB.  flag: 0 converged, 1 maxit
reached, 2 preconditioner ill-conditioned (unused here: M1/M2 are
accepted only as [] or a matrix applied as (M1*M2)\\v -- see below),
3 stagnated.  relres = ||b - A x|| / ||b||.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _matrix(v, what):
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"lsqr: {what} ماتریس ناتهی است")
        if np.iscomplexobj(a):
            raise EvalError("lsqr: این پیاده‌سازی حقیقی است")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"lsqr: {what} نباید NaN یا Inf داشته باشد")
        return a

    def _is_empty(v):
        a = H["as_array"](v) if not isinstance(v, str) else None
        return isinstance(a, np.ndarray) and a.size == 0

    def lsqr(it, a):
        if len(a) < 2:
            raise EvalError(
                "lsqr دست‌کم دو ورودی می‌خواهد: "
                "[x, flag, relres, iter] = lsqr(A, b, tol, maxit)")
        b = _matrix(a[1], "b")
        if b.shape[1] != 1:
            raise EvalError("lsqr: b بردار ستونی است")
        b = b.ravel()
        m = len(b)

        # Operator: matrix, or handle f(x, 'notransp'/'transp').
        Amat = None
        try:
            Amat = _matrix(a[0], "A")
        except EvalError:
            Amat = None
        if Amat is not None:
            if Amat.shape[0] != m:
                raise EvalError(
                    "lsqr: شمار سطرهای A و b باید برابر باشد")
            n = Amat.shape[1]
            Aop = lambda v: Amat @ v
            ATop = lambda v: Amat.T @ v
        else:
            fun = a[0]

            def call(v, mode):
                args = [v.reshape(-1, 1), mode]
                if isinstance(fun, str):
                    out = it.call_named(fun, args, 1)
                else:
                    try:
                        out = it.call_handle(fun, args, 1)
                    except AttributeError:
                        raise EvalError(
                            "lsqr: A ماتریس یا دستگیرهٔ تابع است"
                        ) from None
                arr = H["as_array"](out)
                if not isinstance(arr, np.ndarray) \
                        or np.iscomplexobj(arr):
                    raise EvalError(
                        "lsqr: دستگیرهٔ A باید بردار حقیقی برگرداند")
                return np.asarray(arr, dtype=float).ravel()

            # Probe with b-sized identity direction to learn n:
            # A' * b has length n.
            probe = call(b.copy(), "transp")
            n = len(probe)
            if n == 0:
                raise EvalError("lsqr: دستگیرهٔ A بردار تهی برگرداند")
            Aop = lambda v: call(v, "notransp")
            ATop = lambda v: call(v, "transp")

        tol = 1e-6
        if len(a) > 2 and not _is_empty(a[2]):
            tol = float(H["scalar"](a[2]))
            if not (tol > 0 and math.isfinite(tol)):
                raise EvalError("lsqr: tol اسکالر مثبت متناهی است")
        maxit = min(m, n) if Amat is not None else 100
        if len(a) > 3 and not _is_empty(a[3]):
            mf = float(H["scalar"](a[3]))
            if mf != int(mf) or mf < 1:
                raise EvalError("lsqr: maxit عدد صحیح مثبت است")
            maxit = int(mf)
        # Preconditioners M1, M2: [] or matrices; apply (M1 M2)^{-1}
        # to the search direction each iteration (right prec.).
        prec = None
        if len(a) > 5 and not (_is_empty(a[4]) and _is_empty(a[5])):
            M1 = np.eye(n) if _is_empty(a[4]) else _matrix(a[4], "M1")
            M2 = np.eye(n) if _is_empty(a[5]) else _matrix(a[5], "M2")
            if M1.shape != (n, n) or M2.shape != (n, n):
                raise EvalError(
                    f"lsqr: M1 و M2 باید {n}×{n} باشند")
            try:
                Minv = np.linalg.inv(M1 @ M2)
            except np.linalg.LinAlgError:
                raise EvalError(
                    "lsqr: پیش‌شرط‌ساز M1*M2 تکین است") from None
            prec = lambda v: Minv @ v
        x = np.zeros(n)
        if len(a) > 6 and not _is_empty(a[6]):
            x0 = _matrix(a[6], "x0")
            if x0.size != n:
                raise EvalError(f"lsqr: x0 باید {n} مؤلفه داشته باشد")
            x = x0.ravel().copy()
        damp = 0.0
        if len(a) > 7 and not _is_empty(a[7]):
            damp = float(H["scalar"](a[7]))
            if damp < 0 or not math.isfinite(damp):
                raise EvalError("lsqr: damp نامنفی و متناهی است")
        if len(a) > 8:
            raise EvalError("lsqr: ورودی اضافی داده شد")

        if prec is not None and damp > 0:
            raise EvalError(
                "lsqr: پیش‌شرط‌ساز و damp با هم در این پیاده‌سازی "
                "نمی‌شوند؛ یکی را برگزین")
        # Right preconditioning: iterate on y with Aop2 = A M^{-1},
        # x = x0 + M^{-1} y.  Damping folds in as the augmented
        # system [A; damp I] x = [b; 0] handled by extending the
        # bidiagonalization vectors -- exact, no scalar tricks.
        if prec is not None:
            Minv = prec  # apply-function for M^{-1}
            # M^{-1} need not be symmetric: ATop2 = (M^{-1})' A'
            # requires the matrix; recover it column by column.
            Minv_mat = np.column_stack(
                [Minv(np.eye(n)[:, j]) for j in range(n)])
            Aop2 = lambda v: Aop(Minv_mat @ v)
            ATop2 = lambda v: Minv_mat.T @ ATop(v)
            finish = lambda y: x + Minv_mat @ y
        else:
            Aop2, ATop2 = Aop, ATop
            finish = lambda y: x + y
        # Augmented operator (damp) on the correction y.
        if damp > 0:
            Aaug = lambda v: np.concatenate([Aop2(v), damp * v])
            AaugT = lambda u: ATop2(u[:m]) + damp * u[m:]
            r0 = np.concatenate([b - Aop(x), -damp * x])
        else:
            Aaug, AaugT = Aop2, ATop2
            r0 = b - Aop(x)
        bnorm = np.linalg.norm(b)
        beta = np.linalg.norm(r0)
        resvec = [float(np.linalg.norm(b - Aop(x)))]
        y = np.zeros(n)
        if beta == 0:
            return H["multi_out"](it, [
                x.reshape(-1, 1), np.array([[0.0]]),
                np.array([[0.0]]), np.array([[0.0]]),
                np.array(resvec).reshape(-1, 1)])
        u = r0 / beta
        v = AaugT(u)
        alpha = np.linalg.norm(v)
        if alpha == 0:
            rel = resvec[0] / bnorm if bnorm else resvec[0]
            return H["multi_out"](it, [
                x.reshape(-1, 1), np.array([[0.0]]),
                np.array([[rel]]), np.array([[0.0]]),
                np.array(resvec).reshape(-1, 1)])
        v = v / alpha
        w = v.copy()
        phibar, rhobar = beta, alpha
        flag, iters = 1, maxit
        Anorm = alpha
        for k in range(1, maxit + 1):
            u_new = Aaug(v) - alpha * u
            beta = np.linalg.norm(u_new)
            if beta > 0:
                u = u_new / beta
                v_new = AaugT(u) - beta * v
                alpha = np.linalg.norm(v_new)
                if alpha > 0:
                    v = v_new / alpha
            rho = math.hypot(rhobar, beta)
            cs, sn = rhobar / rho, beta / rho
            theta = sn * alpha
            rhobar = -cs * alpha
            phi = cs * phibar
            phibar = sn * phibar
            y = y + (phi / rho) * w
            w = v - (theta / rho) * w
            iters = k
            xk = finish(y)
            resid = np.linalg.norm(b - Aop(xk))
            resvec.append(float(resid))
            Anorm = max(Anorm, alpha, beta)
            grad = np.linalg.norm(ATop(b - Aop(xk))
                                  - damp * damp * xk)
            if grad <= tol * Anorm * max(resid, 1e-300) \
                    or resid <= tol * bnorm:
                flag = 0
                break
            if beta == 0 or alpha == 0:
                flag = 0
                break
        xk = finish(y)
        resid = np.linalg.norm(b - Aop(xk))
        relres = resid / bnorm if bnorm > 0 else resid
        return H["multi_out"](it, [
            xk.reshape(-1, 1), np.array([[float(flag)]]),
            np.array([[relres]]), np.array([[float(iters)]]),
            np.array(resvec).reshape(-1, 1)])

    return {"lsqr": (
        lsqr,
        "[x, flag, relres, iter, resvec] = lsqr(A, b, tol, maxit, "
        "M1, M2, x0, damp)\n"
        "کمترین مربعات تکراری پیج-ساندرز (دوقطری‌سازی گالوب-کاهان، "
        "بی‌تشکیل A'*A): min ||A*x-b|| و با damp>0 جملهٔ "
        "damp^2*||x||^2 افزوده می‌شود. A می‌تواند دستگیرهٔ "
        "@(x,mode) با mode برابر 'notransp'/'transp' باشد؛ flag صفر "
        "یعنی همگرایی و یک یعنی رسیدن به maxit.\n"
        "مثال: [x, flag] = lsqr([1 0; 0 1; 1 1], [1; 2; 3], 1e-10, 50);",
        (-1, 5), "جبر خطی")}
