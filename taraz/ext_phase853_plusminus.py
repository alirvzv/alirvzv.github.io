"""Phase 853: plusminus -- regularised adjusted plus-minus (RAPM).

Stints are rows of a design matrix X (one column per player,
+1 for home players on court, -1 for away players) with outcome
y = point differential (per 100 possessions by convention) and
optional possession weights.  Ratings are the ridge solution
(X'WX + lambda*I)^-1 X'W(y - homeIntercept) with the home-court
intercept fitted unpenalised, which stabilises the collinear
lineup design that makes raw plus-minus explode.  info reports
the intercept, fitted values, residuals, weighted R^2, the
effective degrees of freedom trace of the hat matrix and
approximate standard errors.  lambda=0 recovers OLS when the
design is invertible.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def plusminus(it, a):
        if not 2 <= len(a) <= 4:
            raise EvalError(
                "plusminus دو تا چهار ورودی می‌خواهد: "
                "[ratings, info] = plusminus(X, y, lambda, "
                "weights) که X ماتریس حضور بازیکنان در هر مقطع "
                "است")
        try:
            X = np.asarray(H["as_array"](a[0]), dtype=float)
            y = np.asarray(H["as_array"](a[1]), dtype=float)
        except Exception:
            raise EvalError("plusminus: X و y عددی‌اند") from None
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise EvalError("plusminus: X ماتریس مقطع در بازیکن "
                            "ناتهی است")
        if y.size != X.shape[0] or min(y.shape) != 1:
            raise EvalError("plusminus: y برداری به طول شمار "
                            "مقطع‌هاست")
        y = y.ravel()
        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise EvalError("plusminus: ورودی‌ها متناهی‌اند")
        if X.shape[0] > 1000000 or X.shape[1] > 5000:
            raise EvalError("plusminus: اندازهٔ X بیش از حد مجاز "
                            "است")
        lam = 100.0
        if len(a) > 2:
            try:
                lam = float(H["scalar"](a[2]))
            except Exception:
                raise EvalError("plusminus: lambda عدد اسکالر "
                                "است") from None
            if not math.isfinite(lam) or lam < 0:
                raise EvalError("plusminus: lambda نامنفی است")
        w = np.ones(X.shape[0])
        if len(a) > 3:
            try:
                w = np.asarray(H["as_array"](a[3]), dtype=float)
            except Exception:
                raise EvalError("plusminus: weights بردار عددی "
                                "است") from None
            if w.size != X.shape[0] or min(w.shape) != 1:
                raise EvalError("plusminus: weights به طول شمار "
                                "مقطع‌هاست")
            w = w.ravel()
            if np.any(w <= 0) or not np.all(np.isfinite(w)):
                raise EvalError("plusminus: هر وزن مثبت است")
        n_stints, n_players = X.shape
        sw = np.sqrt(w)
        Xw = X * sw[:, None]
        yw = y * sw
        # Unpenalised intercept: centre out the weighted mean
        # direction, solve ridge on the residualised design.
        ones = sw.copy()
        denom = float(ones @ ones)
        Xc = Xw - np.outer(ones, (ones @ Xw) / denom)
        yc = yw - ones * (float(ones @ yw) / denom)
        A = Xc.T @ Xc + lam * np.eye(n_players)
        b = Xc.T @ yc
        try:
            ratings = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            raise EvalError(
                "plusminus: دستگاه تکین است؛ lambda مثبت بدهید") \
                from None
        intercept = float((ones @ (yw - Xw @ ratings)) / denom)
        fitted = intercept + X @ ratings
        resid = y - fitted
        ybar = float(np.sum(w * y) / np.sum(w))
        ss_tot = float(np.sum(w * (y - ybar) ** 2))
        ss_res = float(np.sum(w * resid ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        # Effective df: trace(Xc (Xc'Xc+lam I)^-1 Xc') + 1.
        try:
            Ainv_Xct = np.linalg.solve(A, Xc.T)
            eff_df = float(np.sum(Xc.T * Ainv_Xct)) + 1.0
            dof = max(n_stints - eff_df, 1.0)
            sigma2 = ss_res / dof
            # Sandwich-free approx: sigma^2 * diag(A^-1 Xc'Xc A^-1)
            Ainv = np.linalg.solve(A, np.eye(n_players))
            cov = sigma2 * Ainv @ (Xc.T @ Xc) @ Ainv
            se = np.sqrt(np.maximum(np.diag(cov), 0.0))
        except np.linalg.LinAlgError:
            eff_df = float("nan")
            se = np.full(n_players, float("nan"))
        raw = np.zeros(n_players)
        minutes = np.zeros(n_players)
        for j in range(n_players):
            on = X[:, j] != 0
            minutes[j] = np.sum(w[on])
            if np.any(on):
                raw[j] = float(np.sum(w[on] * X[on, j] * y[on])
                               / np.sum(w[on]))
        fields = ["ratings", "intercept", "fitted", "residuals",
                  "rSquared", "effectiveDf", "standardErrors",
                  "rawPlusMinus", "possessions", "lambda"]
        info = StructArray(fields, [[{
            "ratings": np.array([ratings], dtype=float),
            "intercept": num(intercept),
            "fitted": np.array([fitted], dtype=float),
            "residuals": np.array([resid], dtype=float),
            "rSquared": num(r2),
            "effectiveDf": num(eff_df),
            "standardErrors": np.array([se], dtype=float),
            "rawPlusMinus": np.array([raw], dtype=float),
            "possessions": np.array([minutes], dtype=float),
            "lambda": num(lam),
        }]])
        return multi_out(it, [np.array([ratings], dtype=float),
                              info])

    return {"plusminus": (
        plusminus,
        "[ratings, info] = plusminus(X, y, lambda, weights)\n"
        "پلاس-مینوس تعدیل‌شدهٔ تنظیم‌شده (RAPM): هر سطر X یک "
        "مقطع بازی است با ۱ برای بازیکنان میزبان حاضر، -۱ برای "
        "مهمانان حاضر و صفر برای غایبان؛ y تفاضل امتیاز همان مقطع "
        "(به قرارداد، در هر ۱۰۰ مالکیت) و weights شمار مالکیت "
        "هر مقطع است. رتبهٔ هر بازیکن حل ریج "
        "(X'WX+lambda*I)^-1 X'W(y-intercept) است با عرض از "
        "مبدأ میزبانی بی‌جریمه؛ تنظیم، هم‌خطی ترکیب‌های ثابت را "
        "که پلاس-مینوس خام را منفجر می‌کند مهار می‌کند و "
        "lambda=0 کمترین مربعات معمولی را بازمی‌گرداند. info عرض "
        "از مبدأ، مقادیر برازش‌شده و مانده‌ها، R^2 وزن‌دار، "
        "درجهٔ آزادی مؤثر، خطای معیار تقریبی و پلاس-مینوس خام هر "
        "بازیکن را می‌دهد.\n"
        "مثال: [ratings, info] = plusminus([1 1 -1 -1; 1 -1 1 "
        "-1; 1 1 1 -1; -1 1 -1 1], [6; 2; 10; -4], 1)",
        (-1, 2), "ورزش و بازی")}
