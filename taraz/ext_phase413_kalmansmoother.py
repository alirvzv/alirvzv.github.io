"""Phase 413: kalmansmoother - RTS smoother and EM for state space.

Linear Gaussian state-space model
    x(t+1) = A x(t) + w,  w ~ N(0, Q)
    y(t)   = H x(t) + v,  v ~ N(0, R)
with y given row-per-time.  The Kalman filter gives the exact log
likelihood and filtered states; the Rauch-Tung-Striebel smoother
gives E[x(t) | y(1..T)] and its covariance at every t.  With
'EM', true the noise covariances Q and R (and the initial mean
and covariance) are re-estimated by expectation-maximisation
(Shumway-Stoffer), with the exact log likelihood reported at each
iteration so monotone ascent is checkable.  Defaults are the
scalar local-level model A=H=1.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what):
        try:
            a = as_array(v)
        except EvalError:
            raise EvalError(
                f"kalmansmoother: {what} ماتریس عددی است") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0 \
                or np.iscomplexobj(a):
            raise EvalError(
                f"kalmansmoother: {what} ماتریس عددی حقیقی ناتهی است")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"kalmansmoother: {what} باید متناهی باشد")
        return a

    def kalmansmoother(it, a):
        if len(a) < 1:
            raise EvalError(
                "kalmansmoother دست‌کم یک ورودی می‌خواهد: "
                "[xs, Ps, info] = kalmansmoother(y, 'Q', 0.1, "
                "'R', 1, 'EM', true)")
        y_mat = mat(a[0], "y")
        if y_mat.shape[1] == 1 or y_mat.shape[0] == 1:
            y_mat = y_mat.reshape(-1, 1)
        t_len, m = y_mat.shape
        if t_len < 3:
            raise EvalError(
                "kalmansmoother: دست‌کم سه مشاهدهٔ زمانی لازم است")
        opts = name_value("kalmansmoother", list(a[1:]),
                          ["A", "H", "Q", "R", "x0", "P0", "EM",
                           "maxIter", "tol"])

        def opt_mat(key, default):
            if key not in opts:
                return np.array(default, dtype=float)
            v = mat(opts[key], key)
            return v

        def opt_scalar(key, default):
            if key not in opts:
                return float(default)
            v = mat(opts[key], key)
            if v.size != 1:
                raise EvalError(f"kalmansmoother: {key} اسکالر است")
            return float(v.ravel()[0])

        A = opt_mat("A", [[1.0]])
        Hm = opt_mat("H", [[1.0]])
        if A.shape[0] != A.shape[1]:
            raise EvalError("kalmansmoother: A ماتریس مربعی گذار است")
        d = A.shape[0]
        if Hm.shape != (m, d):
            raise EvalError(
                "kalmansmoother: H باید m در d باشد (m شمار "
                "مشاهده‌ها، d بعد حالت)")
        Q = opt_mat("Q", np.eye(d))
        if Q.size == 1:
            Q = np.eye(d) * float(Q.ravel()[0])
        R = opt_mat("R", np.eye(m))
        if R.size == 1:
            R = np.eye(m) * float(R.ravel()[0])
        if Q.shape != (d, d) or R.shape != (m, m):
            raise EvalError(
                "kalmansmoother: Q باید d در d و R باید m در m باشد")
        for name_, M in (("Q", Q), ("R", R)):
            if np.min(np.linalg.eigvalsh(0.5 * (M + M.T))) < -1e-10:
                raise EvalError(
                    f"kalmansmoother: {name_} نیمه‌معین مثبت باشد")
        if np.min(np.linalg.eigvalsh(0.5 * (R + R.T))) <= 0:
            raise EvalError("kalmansmoother: R معین مثبت باشد")
        x0 = opt_mat("x0", np.zeros((d, 1))).ravel()
        if len(x0) != d:
            raise EvalError("kalmansmoother: x0 بردار به طول d است")
        P0 = opt_mat("P0", np.eye(d) * 10.0)
        if P0.size == 1:
            P0 = np.eye(d) * float(P0.ravel()[0])
        if P0.shape != (d, d):
            raise EvalError("kalmansmoother: P0 باید d در d باشد")
        do_em = False
        if "EM" in opts:
            em_v = opts["EM"]
            em_arr = as_array(em_v)
            if isinstance(em_arr, np.ndarray) and em_arr.size == 1:
                do_em = bool(em_arr.ravel()[0])
            else:
                raise EvalError(
                    "kalmansmoother: EM مقدار منطقی true یا false است")
        max_iter = int(opt_scalar("maxIter", 100))
        if not 1 <= max_iter <= 10000:
            raise EvalError(
                "kalmansmoother: maxIter میان 1 و 10000 است")
        tol = opt_scalar("tol", 1e-8)
        if tol <= 0:
            raise EvalError("kalmansmoother: tol مثبت است")

        def filter_smooth(Q, R, x0, P0):
            xf = np.empty((t_len, d))
            Pf = np.empty((t_len, d, d))
            xp = np.empty((t_len, d))
            Pp = np.empty((t_len, d, d))
            log_lik = 0.0
            x_pred, P_pred = x0.copy(), P0.copy()
            for t in range(t_len):
                xp[t], Pp[t] = x_pred, P_pred
                innov = y_mat[t] - Hm @ x_pred
                S = Hm @ P_pred @ Hm.T + R
                S = 0.5 * (S + S.T)
                sign, logdet = np.linalg.slogdet(S)
                if sign <= 0:
                    raise EvalError(
                        "kalmansmoother: کوواریانس نوآوری معین مثبت "
                        "نیست")
                S_inv = np.linalg.inv(S)
                log_lik += -0.5 * (m * math.log(2 * math.pi)
                                   + logdet
                                   + float(innov @ S_inv @ innov))
                K = P_pred @ Hm.T @ S_inv
                xf[t] = x_pred + K @ innov
                Pf[t] = P_pred - K @ Hm @ P_pred
                Pf[t] = 0.5 * (Pf[t] + Pf[t].T)
                x_pred = A @ xf[t]
                P_pred = A @ Pf[t] @ A.T + Q
                P_pred = 0.5 * (P_pred + P_pred.T)
            xs = np.empty((t_len, d))
            Ps = np.empty((t_len, d, d))
            P_lag = np.empty((t_len, d, d))  # Cov(x_t, x_{t-1}|y)
            xs[-1], Ps[-1] = xf[-1], Pf[-1]
            J = np.empty((max(t_len - 1, 1), d, d))
            for t in range(t_len - 2, -1, -1):
                J[t] = Pf[t] @ A.T @ np.linalg.inv(Pp[t + 1])
                xs[t] = xf[t] + J[t] @ (xs[t + 1] - xp[t + 1])
                Ps[t] = Pf[t] + J[t] @ (Ps[t + 1] - Pp[t + 1]) @ J[t].T
                Ps[t] = 0.5 * (Ps[t] + Ps[t].T)
            # Lag-one smoothed covariances (Shumway-Stoffer).
            if t_len >= 2:
                P_lag[-1] = (np.eye(d) - (Pp[-1] @ Hm.T
                             @ np.linalg.inv(
                                 Hm @ Pp[-1] @ Hm.T + R)) @ Hm) \
                    @ A @ Pf[-2]
                for t in range(t_len - 2, 0, -1):
                    P_lag[t] = Pf[t] @ J[t - 1].T + J[t] @ (
                        P_lag[t + 1] - A @ Pf[t]) @ J[t - 1].T
            return log_lik, xf, Pf, xs, Ps, P_lag

        log_lik, xf, Pf, xs, Ps, P_lag = filter_smooth(Q, R, x0, P0)
        ll_trace = [log_lik]
        if do_em:
            for _ in range(max_iter):
                # M-step for Q, R, x0, P0 with A, H fixed.
                S00 = sum(Ps[t] + np.outer(xs[t], xs[t])
                          for t in range(t_len - 1))
                S11 = sum(Ps[t] + np.outer(xs[t], xs[t])
                          for t in range(1, t_len))
                S10 = sum(P_lag[t] + np.outer(xs[t], xs[t - 1])
                          for t in range(1, t_len))
                Q_new = (S11 - A @ S10.T - S10 @ A.T
                         + A @ S00 @ A.T) / (t_len - 1)
                Q_new = 0.5 * (Q_new + Q_new.T)
                # Keep Q PSD against rounding.
                evals, evecs = np.linalg.eigh(Q_new)
                Q_new = evecs @ np.diag(np.maximum(evals, 0.0)) \
                    @ evecs.T
                resid_ss = sum(
                    np.outer(y_mat[t] - Hm @ xs[t],
                             y_mat[t] - Hm @ xs[t])
                    + Hm @ Ps[t] @ Hm.T for t in range(t_len))
                R_new = resid_ss / t_len
                R_new = 0.5 * (R_new + R_new.T)
                x0_new = xs[0].copy()
                P0_new = Ps[0].copy()
                ll_new, xf, Pf, xs, Ps, P_lag = filter_smooth(
                    Q_new, R_new, x0_new, P0_new)
                Q, R, x0, P0 = Q_new, R_new, x0_new, P0_new
                ll_trace.append(ll_new)
                if abs(ll_new - log_lik) < tol * (1 + abs(ll_new)):
                    log_lik = ll_new
                    break
                log_lik = ll_new

        row = {
            "logLik": num(log_lik),
            "logLikTrace": np.array(ll_trace).reshape(-1, 1),
            "xFilt": xf,
            "xSmooth": xs,
            "Q": Q,
            "R": R,
            "x0": x0.reshape(-1, 1),
            "iterations": num(len(ll_trace) - 1),
            "EM": H["logical_scalar"](do_em),
        }
        info = StructArray(list(row), [[row]])
        # Ps returned as a 3-D stack flattened per time: T x d^2
        # (row t is Ps(t) column-major), documented in help.
        ps_flat = np.array([Ps[t].ravel(order="F")
                            for t in range(t_len)])
        return multi_out(it, [xs, ps_flat, info])

    help_text = (
        "[xs, Ps, info] = kalmansmoother(y [, 'A', A, 'H', H, "
        "'Q', Q, 'R', R, 'x0', x0, 'P0', P0, 'EM', true])\n"
        "هموارساز رائوخ-تانگ-اشتریبل و EM برای مدل فضای حالت خطی "
        "گاوسی x(t+1)=A*x(t)+w و y(t)=H*x(t)+v؛ y هر سطر یک زمان "
        "است و پیش‌فرض مدل سطح محلی اسکالر است. xs میانگین هموار "
        "حالت در هر زمان، Ps کوواریانس هموار (سطر t ماتریس d در d "
        "به ترتیب ستونی) و info لگاریتم درست‌نمایی دقیق، حالت‌های "
        "فیلترشده و Q و R است. با 'EM', true کوواریانس‌های نویز Q "
        "و R و آغازین با امید-بیشینه‌سازی برآورد می‌شوند و رد "
        "درست‌نمایی در info.logLikTrace صعود یکنوا را نشان می‌دهد.\n"
        "مثال: y = [1; 1.2; 0.9; 1.4; 1.8; 2.1]; [xs, Ps, info] = "
        "kalmansmoother(y, 'Q', 0.1, 'R', 0.5, 'EM', true)")
    return {"kalmansmoother": (kalmansmoother, help_text, (-1, 3),
                               "آمار و احتمال")}
