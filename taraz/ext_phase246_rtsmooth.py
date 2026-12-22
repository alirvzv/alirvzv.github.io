"""Phase 246: Rauch-Tung-Striebel Kalman smoother.

The core already owns the name ``kalmansmooth``, so the extension
registers the same algorithm as ``rtsmooth`` instead of shadowing it.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]

    def _mat(v, name):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) \
                or arr.size == 0:
            raise EvalError(f"rtsmooth: {name} باید ماتریس عددی حقیقی ناتهی باشد")
        arr = np.asarray(arr, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"rtsmooth: {name} نباید نامتناهی باشد")
        return arr

    def _check_cov(P, name, strict=False):
        if np.max(np.abs(P - P.T)) > 1e-10 * max(1.0, np.max(np.abs(P))):
            raise EvalError(f"rtsmooth: {name} باید متقارن باشد")
        eig = np.linalg.eigvalsh(0.5 * (P + P.T))
        tol = 1e-10 * max(1.0, eig[-1])
        if strict and eig[0] <= tol:
            raise EvalError(f"rtsmooth: {name} باید معین مثبت باشد")
        if not strict and eig[0] < -tol:
            raise EvalError(f"rtsmooth: {name} باید نیمه‌معین مثبت باشد")

    def rtsmooth(it, a):
        if len(a) != 7:
            raise EvalError(
                "rtsmooth هفت ورودی می‌خواهد: "
                "rtsmooth(y, A, C, Q, R, x0, P0)")
        y = _mat(a[0], "y (مشاهده‌ها)")
        A = _mat(a[1], "A (ماتریس گذار حالت)")
        C = _mat(a[2], "C (ماتریس مشاهده)")
        Q = _mat(a[3], "Q (کوواریانس نویز فرایند)")
        R = _mat(a[4], "R (کوواریانس نویز مشاهده)")
        x0 = _mat(a[5], "x0 (حالت آغازین)")
        P0 = _mat(a[6], "P0 (کوواریانس آغازین)")
        if A.shape[0] != A.shape[1]:
            raise EvalError("rtsmooth: A باید مربعی باشد")
        n = A.shape[0]
        if C.shape[1] != n:
            raise EvalError("rtsmooth: شمار ستون‌های C باید با بُعد حالت برابر باشد")
        m = C.shape[0]
        if y.shape[0] != m:
            raise EvalError(
                "rtsmooth: شمار سطرهای y باید با بُعد مشاهده (سطرهای C) "
                "برابر باشد؛ y ماتریس m×T است")
        if Q.shape != (n, n) or P0.shape != (n, n):
            raise EvalError("rtsmooth: Q و P0 باید n×n باشند")
        if R.shape != (m, m):
            raise EvalError("rtsmooth: R باید m×m باشد")
        if x0.size != n:
            raise EvalError("rtsmooth: x0 باید بردار حالت به طول n باشد")
        _check_cov(Q, "Q")
        _check_cov(P0, "P0")
        _check_cov(R, "R", strict=True)
        T = y.shape[1]
        x = x0.ravel().astype(float)
        P = 0.5 * (P0 + P0.T)
        Q = 0.5 * (Q + Q.T)
        R = 0.5 * (R + R.T)
        xf = np.zeros((n, T)); Pf = np.zeros((n, n, T))
        xp = np.zeros((n, T)); Pp = np.zeros((n, n, T))
        for t in range(T):
            if t > 0:
                x = A @ x
                P = A @ P @ A.T + Q
                P = 0.5 * (P + P.T)
            xp[:, t] = x; Pp[:, :, t] = P
            S = C @ P @ C.T + R
            try:
                K = np.linalg.solve(S.T, (P @ C.T).T).T
            except np.linalg.LinAlgError:
                raise EvalError(
                    "rtsmooth: کوواریانس نوآوری تکین است؛ R را بنگر") from None
            x = x + K @ (y[:, t] - C @ x)
            I_KC = np.eye(n) - K @ C
            P = I_KC @ P @ I_KC.T + K @ R @ K.T
            P = 0.5 * (P + P.T)
            xf[:, t] = x; Pf[:, :, t] = P
        xs = xf.copy()
        Ps = Pf.copy()
        for t in range(T - 2, -1, -1):
            try:
                G = np.linalg.solve(Pp[:, :, t + 1].T,
                                    (Pf[:, :, t] @ A.T).T).T
            except np.linalg.LinAlgError:
                raise EvalError(
                    "rtsmooth: کوواریانس پیش‌بینی تکین است؛ Q و P0 را بنگر") from None
            xs[:, t] = xf[:, t] + G @ (xs[:, t + 1] - xp[:, t + 1])
            Ps[:, :, t] = Pf[:, :, t] + G @ (
                Ps[:, :, t + 1] - Pp[:, :, t + 1]) @ G.T
            Ps[:, :, t] = 0.5 * (Ps[:, :, t] + Ps[:, :, t].T)
        pdiag = np.array([np.diag(Ps[:, :, t]) for t in range(T)]).T
        pdiag = np.maximum(pdiag, 0.0)
        return multi_out(it, [xs, pdiag])

    help_text = (
        "[xs, Pdiag] = rtsmooth(y, A, C, Q, R, x0, P0)\n"
        "هموارساز کالمن راوخ–تونگ–اشتریبل برای مدل خطی "
        "x(t+1)=A x(t)+w و y(t)=C x(t)+v با کوواریانس‌های Q و R؛ "
        "y ماتریس مشاهده‌های m×T است و x0,P0 پیشین حالت نخست. xs "
        "برآورد هموارشدهٔ حالت در هر زمان (n×T) و Pdiag واریانس‌های "
        "قطری کوواریانس هموارشده است.\n"
        "مثال: [xs, pd] = rtsmooth([2 2], 1, 1, 0, 1, 0, 1)")
    return {"rtsmooth": (rtsmooth, help_text, (7, 2),
                         "پردازش سیگنال و تصویر")}
