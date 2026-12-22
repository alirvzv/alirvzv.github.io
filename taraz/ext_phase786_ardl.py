"""Phase 786: ARDL -- autoregressive distributed lag model.

[b, stats] = ardl(y, X, p, q)
    OLS of y_t on a constant, y_{t-1..t-p} and X_t..X_{t-q}.
    stats carries se/t/p, r2, sigma, residuals and the long-run
    multipliers (sum of each X's lag coefficients)/(1 - sum of the
    autoregressive coefficients).  X may be [] for a pure AR(p).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def mat(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد")
        if np.iscomplexobj(a):
            raise EvalError(f"{name}: داده باید حقیقی باشد")
        a = a.astype(float)
        if a.size and not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: دادهٔ گمشده یا نامتناهی پذیرفته نیست")
        return a

    def ardl(it, a):
        if not 1 <= len(a) <= 4:
            raise EvalError("ardl یک تا چهار ورودی می‌خواهد: "
                            "[b, stats] = ardl(y, X, p, q)")
        y = mat("ardl", a[0])
        if min(y.shape) != 1 or y.size == 0:
            raise EvalError("ardl: y بردار سری زمانی است")
        y = y.ravel()
        T = len(y)
        X = np.empty((T, 0))
        if len(a) >= 2:
            X = mat("ardl", a[1])
            if X.size == 0:
                X = np.empty((T, 0))
            elif X.shape[0] != T:
                raise EvalError("ardl: شمار سطرهای X و y برابر نیست")
        p, q = 1, 0
        if len(a) >= 3:
            p = float(H["scalar"](a[2]))
        if len(a) >= 4:
            q = float(H["scalar"](a[3]))
        if p != int(p) or not 1 <= p <= 12:
            raise EvalError("ardl: p شمار وقفه‌های y و عدد صحیح میان "
                            "۱ و ۱۲ است")
        if q != int(q) or not 0 <= q <= 12:
            raise EvalError("ardl: q شمار وقفه‌های X و عدد صحیح میان "
                            "۰ و ۱۲ است")
        p, q = int(p), int(q)
        k = X.shape[1]
        if k == 0:
            q = 0
        L = max(p, q)
        n = T - L
        cols = [np.ones(n)]
        for j in range(1, p + 1):
            cols.append(y[L - j:T - j])
        for j in range(0, q + 1):
            for c in range(k):
                cols.append(X[L - j:T - j, c])
        D = np.column_stack(cols)
        yy = y[L:]
        m = D.shape[1]
        if n <= m:
            raise EvalError(f"ardl: مشاهدهٔ مؤثر ({n}) از پارامترها "
                            f"({m}) بیشتر نیست؛ سری بلندتر یا وقفهٔ "
                            "کمتر لازم است")
        if np.linalg.matrix_rank(D) < m:
            raise EvalError("ardl: ستون‌های طراحی وابستهٔ خطی‌اند")
        from scipy import stats as _st
        XtX_inv = np.linalg.inv(D.T @ D)
        b = XtX_inv @ (D.T @ yy)
        resid = yy - D @ b
        dof = n - m
        sigma2 = float(resid @ resid) / dof
        se = np.sqrt(np.maximum(np.diag(XtX_inv) * sigma2, 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            tstat = np.where(se > 0, b / np.where(se > 0, se, 1), np.inf)
        pval = 2 * _st.t.sf(np.abs(tstat), dof)
        tss = float(np.sum((yy - yy.mean()) ** 2))
        r2 = 1 - float(resid @ resid) / tss if tss > 0 else float("nan")
        phi_sum = float(np.sum(b[1:1 + p]))
        longrun = np.empty(k)
        for c in range(k):
            s = sum(b[1 + p + j * k + c] for j in range(q + 1))
            den = 1 - phi_sum
            longrun[c] = s / den if abs(den) > 1e-12 else np.inf
        stats = StructArray(
            ["se", "t", "p", "r2", "sigma", "longrun", "resid",
             "nobs", "dof"],
            [[{"se": se.reshape(-1, 1), "t": tstat.reshape(-1, 1),
               "p": pval.reshape(-1, 1), "r2": np.array([[r2]]),
               "sigma": np.array([[np.sqrt(sigma2)]]),
               "longrun": longrun.reshape(-1, 1),
               "resid": resid.reshape(-1, 1),
               "nobs": np.array([[float(n)]]),
               "dof": np.array([[float(dof)]])}]])
        return multi_out(it, [b.reshape(-1, 1), stats])

    return {
        "ardl": (ardl,
                 "[b, stats] = ardl(y, X, p, q)\n"
                 "مدل خودرگرسیون با وقفه‌های توزیعی: y بر ثابت و "
                 "وقفه‌های ۱ تا p خودش و وقفه‌های ۰ تا q ستون‌های X "
                 "با کمترین مربعات برآورد می‌شود (پیش‌فرض p=1 و q=0؛ "
                 "X تهی یعنی AR خالص). stats خطای معیار و t و p و R2 "
                 "و مانده‌ها و ضریب بلندمدت هر متغیر X ــ مجموع "
                 "ضرایب وقفه‌هایش تقسیم بر یک منهای مجموع ضرایب "
                 "خودرگرسیون ــ را دارد.\n"
                 "مثال: [b, stats] = ardl(cumsum(sin((1:60)') + "
                 "0.4*cos(0.31*(1:60)')), cos(0.7*(1:60)') + "
                 "0.3*sin(1.3*(1:60)'), 2, 1)",
                 (4, 2), "مالی و اقتصادسنجی"),
    }
