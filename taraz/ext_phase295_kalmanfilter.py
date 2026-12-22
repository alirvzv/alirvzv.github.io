"""Phase 295: kalmanfilter - linear Gaussian state-space filtering.

Replacement topic: the requested names 'hmmdecode'/'hmmtrain'
already exist in mr.BUILTINS (phase 187); this is the continuous-state
counterpart.  Model: x_t = A x_{t-1} + w, w ~ N(0,Q);
y_t = H x_t + v, v ~ N(0,R).  Kalman filter (Joseph-form covariance
update), Rauch-Tung-Striebel smoother, exact Gaussian log-likelihood
from the innovations, and NaN observations treated as missing
(prediction only, no update).
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def err(msg):
        raise EvalError(msg)

    def num(x):
        return np.array([[float(x)]])

    def real_mat(v, what, allow_nan=False):
        if text_of(v) is not None:
            err(f"kalmanfilter: {what} عددی است، نه رشته")
        a = as_array(v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            err(f"kalmanfilter: {what} ماتریس دوبعدی ناتهی است")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err(f"kalmanfilter: {what} باید حقیقی باشد")
            a = a.real
        a = a.astype(float)
        if np.any(np.isinf(a)):
            err(f"kalmanfilter: {what} نباید Inf داشته باشد")
        if not allow_nan and np.any(np.isnan(a)):
            err(f"kalmanfilter: {what} نباید NaN داشته باشد")
        return a

    def kalmanfilter(it, a):
        if len(a) != 7:
            err("kalmanfilter هفت ورودی می‌خواهد: [xf, Pf, loglik, "
                "info] = kalmanfilter(y, A, H, Q, R, x0, P0)")
        y = real_mat(a[0], "y", allow_nan=True)
        if min(y.shape) == 1:
            y = y.reshape(-1, 1)
        n, m = y.shape
        A = real_mat(a[1], "A")
        Hm = real_mat(a[2], "H")
        Q = real_mat(a[3], "Q")
        R = real_mat(a[4], "R")
        x0v = real_mat(a[5], "x0")
        P0 = real_mat(a[6], "P0")
        if A.shape[0] != A.shape[1]:
            err("kalmanfilter: A مربعی است (d در d)")
        d = A.shape[0]
        if Hm.shape != (m, d):
            err("kalmanfilter: H ابعاد m در d دارد "
                "(m شمار مؤلفه‌های مشاهده)")
        if Q.shape != (d, d) or P0.shape != (d, d):
            err("kalmanfilter: Q و P0 ابعاد d در d دارند")
        if R.shape != (m, m):
            err("kalmanfilter: R ابعاد m در m دارد")
        if x0v.size != d:
            err("kalmanfilter: x0 بردار حالت آغازین با طول d است")
        for name, M in (("Q", Q), ("R", R), ("P0", P0)):
            if not np.allclose(M, M.T, atol=1e-10):
                err(f"kalmanfilter: {name} متقارن است")
            if np.min(np.linalg.eigvalsh((M + M.T) / 2)) < -1e-10:
                err(f"kalmanfilter: {name} نیمه‌معین مثبت است")
        x = x0v.ravel().astype(float)
        P = (P0 + P0.T) / 2
        xf = np.zeros((n, d))
        Pf = np.zeros((d, d, n))
        x_pred_all = np.zeros((n, d))
        P_pred_all = np.zeros((d, d, n))
        innov = np.full((n, m), np.nan)
        innov_var = np.full((n, m), np.nan)
        gains = np.zeros((d, m, n))
        ll = 0.0
        for t in range(n):
            if t > 0:
                x = A @ x
                P = A @ P @ A.T + Q
                P = (P + P.T) / 2
            x_pred_all[t] = x
            P_pred_all[:, :, t] = P
            yt = y[t]
            obs = ~np.isnan(yt)
            if np.any(obs):
                Ho = Hm[obs]
                Ro = R[np.ix_(obs, obs)]
                nu = yt[obs] - Ho @ x
                S = Ho @ P @ Ho.T + Ro
                S = (S + S.T) / 2
                try:
                    sign, logdet = np.linalg.slogdet(S)
                    if sign <= 0:
                        err("kalmanfilter: کوواریانس نوآوری تکین "
                            "است؛ R را بررسی کنید")
                    Sinv_nu = np.linalg.solve(S, nu)
                    K = np.linalg.solve(S.T, (P @ Ho.T).T).T
                except np.linalg.LinAlgError:
                    err("kalmanfilter: کوواریانس نوآوری تکین است")
                ll += -0.5 * (len(nu) * math.log(2 * math.pi)
                              + logdet + nu @ Sinv_nu)
                x = x + K @ nu
                IKH = np.eye(d) - K @ Ho
                P = IKH @ P @ IKH.T + K @ Ro @ K.T  # Joseph form
                P = (P + P.T) / 2
                innov[t, obs] = nu
                innov_var[t, obs] = np.diag(S)
                gains[:, obs, t] = K
            xf[t] = x
            Pf[:, :, t] = P
        # Rauch-Tung-Striebel smoother.
        xs = xf.copy()
        Ps = Pf.copy()
        for t in range(n - 2, -1, -1):
            P_pred = P_pred_all[:, :, t + 1]
            try:
                J = np.linalg.solve(P_pred.T, (Pf[:, :, t] @ A.T).T).T
            except np.linalg.LinAlgError:
                J = Pf[:, :, t] @ A.T @ np.linalg.pinv(P_pred)
            xs[t] = xf[t] + J @ (xs[t + 1] - x_pred_all[t + 1])
            Ps[:, :, t] = Pf[:, :, t] + J @ (Ps[:, :, t + 1]
                                             - P_pred) @ J.T
            Ps[:, :, t] = (Ps[:, :, t] + Ps[:, :, t].T) / 2
        info = StructArray(
            ["smoothed", "smoothedCov", "innovations",
             "innovationVar", "gains", "predicted", "nMissing"],
            [[{
                "smoothed": xs, "smoothedCov": Ps,
                "innovations": innov, "innovationVar": innov_var,
                "gains": gains, "predicted": x_pred_all,
                "nMissing": num(np.sum(np.isnan(y))),
            }]])
        return multi_out(it, [xf, Pf, num(ll), info])

    return {"kalmanfilter": (
        kalmanfilter,
        "[xf, Pf, loglik, info] = kalmanfilter(y, A, H, Q, R, x0, "
        "P0)\n"
        "فیلتر کالمن و هموارساز راوش-تونگ-اشتریبل برای مدل فضای "
        "حالت خطی گاوسی x_t=A x_{t-1}+w و y_t=H x_t+v: xf حالت "
        "فیلترشده (سطر هر زمان)، Pf کوواریانس آن (d در d در n) و "
        "loglik درست‌نمایی دقیق از نوآوری‌هاست. مشاهدهٔ NaN گمشده "
        "شمرده می‌شود (فقط پیش‌بینی). info دارای smoothed و "
        "smoothedCov و innovations و gains است. x0 و P0 پیشین حالت "
        "در زمان نخست‌اند.\n"
        "مثال: [xf, Pf, ll, info] = kalmanfilter([1; 1.2; 0.9; 1.4], "
        "1, 1, 0.01, 0.1, 0, 1)",
        (-1, 4), "آمار و احتمال")}
