"""Phase 779: capm and apt -- factor-model estimation.

capm(assetReturns, marketReturns, riskFree): per-asset OLS of
excess returns on the market excess return -- beta, Jensen alpha,
R^2, residual volatility, correlation and the Treynor ratio.
apt(assetReturns, factorReturns, riskFree): multi-factor OLS with
factor risk premia taken as mean factor excess returns, giving
factor loadings, alpha, R^2 and the APT expected return
rf + beta' * premia per asset.  Assets are columns.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def matrix(v, name):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(f"{name}: ورودی ماتریس عددی است") \
                from None
        if arr.ndim != 2 or arr.size == 0:
            raise EvalError(f"{name}: ماتریس ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"{name}: داده‌ها متناهی‌اند")
        return arr

    def scalar(v, name):
        try:
            x = float(H["scalar"](v))
        except (EvalError, TypeError, ValueError):
            raise EvalError(f"{name}: اسکالر عددی است") from None
        if not math.isfinite(x):
            raise EvalError(f"{name}: متناهی است")
        return x

    def regress(y, x):
        """OLS y ~ 1 + x for each column of y; returns coefs, r2,
        residual std (ddof = k+1)."""
        design = np.column_stack([np.ones(len(x)), x])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        resid = y - design @ coef
        ss_res = (resid ** 2).sum(axis=0)
        ss_tot = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
        r2 = np.where(ss_tot > 0, 1.0 - ss_res / np.maximum(
            ss_tot, 1e-300), 0.0)
        dof = max(len(x) - design.shape[1], 1)
        resid_std = np.sqrt(ss_res / dof)
        return coef, r2, resid_std

    def capm(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "capm دو یا سه ورودی می‌خواهد: [beta, info] = "
                "capm(assetReturns, marketReturns, riskFree)")
        assets = matrix(a[0], "capm assetReturns")
        market = matrix(a[1], "capm marketReturns")
        if min(market.shape) != 1:
            raise EvalError("capm: marketReturns بردار است")
        market = market.ravel()
        if assets.shape[0] != len(market):
            raise EvalError(
                "capm: شمار سطرهای assetReturns با marketReturns "
                "برابر است")
        if min(assets.shape) == 1 and assets.shape[0] == 1:
            assets = assets.T
        if len(market) < 3:
            raise EvalError("capm: دست‌کم سه مشاهده لازم است")
        rf = scalar(a[2], "capm riskFree") if len(a) == 3 else 0.0
        mkt_excess = market - rf
        if np.var(mkt_excess) == 0.0:
            raise EvalError("capm: بازده بازار ثابت است")
        y = assets - rf
        coef, r2, resid_std = regress(y, mkt_excess.reshape(-1, 1))
        alpha, beta = coef[0], coef[1]
        corr = np.array([
            np.corrcoef(y[:, j], mkt_excess)[0, 1]
            if np.std(y[:, j]) > 0 else 0.0
            for j in range(y.shape[1])])
        treynor = np.where(np.abs(beta) > 1e-14,
                           y.mean(axis=0) / np.where(
                               np.abs(beta) > 1e-14, beta, 1.0),
                           np.nan)
        fields = ["alpha", "rSquared", "residualVol", "correlation",
                  "treynorRatio", "marketPremium", "riskFree",
                  "expectedReturn"]
        row = {
            "alpha": alpha.reshape(1, -1),
            "rSquared": r2.reshape(1, -1),
            "residualVol": resid_std.reshape(1, -1),
            "correlation": corr.reshape(1, -1),
            "treynorRatio": treynor.reshape(1, -1),
            "marketPremium": num(mkt_excess.mean()),
            "riskFree": num(rf),
            "expectedReturn": (rf + beta
                               * mkt_excess.mean()).reshape(1, -1),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [beta.reshape(1, -1), info])

    def apt(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "apt دو یا سه ورودی می‌خواهد: [beta, info] = "
                "apt(assetReturns, factorReturns, riskFree)")
        assets = matrix(a[0], "apt assetReturns")
        factors = matrix(a[1], "apt factorReturns")
        if assets.shape[0] != factors.shape[0]:
            raise EvalError(
                "apt: شمار سطرهای assetReturns با factorReturns "
                "برابر است")
        if min(assets.shape) == 1 and assets.shape[0] == 1:
            assets = assets.T
        if min(factors.shape) == 1 and factors.shape[0] == 1:
            factors = factors.T
        n_obs, n_factors = factors.shape
        if n_obs < n_factors + 2:
            raise EvalError(
                "apt: مشاهدات باید از شمار عامل‌ها بیشتر باشد")
        rf = scalar(a[2], "apt riskFree") if len(a) == 3 else 0.0
        premia = (factors - rf).mean(axis=0)
        y = assets - rf
        coef, r2, resid_std = regress(y, factors - rf)
        alpha, beta = coef[0], coef[1:]
        expected = rf + beta.T @ premia
        fields = ["alpha", "rSquared", "residualVol",
                  "factorPremia", "expectedReturn", "riskFree"]
        row = {
            "alpha": alpha.reshape(1, -1),
            "rSquared": r2.reshape(1, -1),
            "residualVol": resid_std.reshape(1, -1),
            "factorPremia": premia.reshape(1, -1),
            "expectedReturn": expected.reshape(1, -1),
            "riskFree": num(rf),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [beta, info])

    return {
        "capm": (
            capm,
            "[beta, info] = capm(assetReturns, marketReturns, "
            "riskFree)\n"
            "برآورد CAPM برای هر دارایی (ستون‌های assetReturns) با "
            "رگرسیون بازده مازاد دارایی بر بازده مازاد بازار: "
            "beta شیب و alpha جنسن عرض از مبدأ است. riskFree "
            "پیش‌فرض صفر و ثابت در هر دوره است. info آلفا، R^2، "
            "نوسان باقیمانده، همبستگی با بازار، نسبت ترینور، صرف "
            "بازار و بازده مورد انتظار CAPM یعنی "
            "rf + beta*marketPremium را برای هر دارایی می‌دهد.\n"
            "مثال: [beta, info] = capm([0.02 0.03; -0.01 0.005; "
            "0.015 0.02; 0.005 0.01; -0.02 -0.015], [0.01; -0.005; "
            "0.008; 0.004; -0.012], 0.001)",
            (-1, 2), "مالی و اقتصادسنجی"),
        "apt": (
            apt,
            "[beta, info] = apt(assetReturns, factorReturns, "
            "riskFree)\n"
            "برآورد مدل چندعاملی APT: رگرسیون بازده مازاد هر "
            "دارایی (ستون‌ها) بر بازده مازاد عامل‌ها "
            "(ستون‌های factorReturns)؛ beta ماتریس بارهای عاملی "
            "با سطر به ازای هر عامل و ستون به ازای هر دارایی است. "
            "صرف ریسک هر عامل میانگین بازده مازاد همان عامل است و "
            "info آلفا، R^2، نوسان باقیمانده، صرف عامل‌ها و بازده "
            "مورد انتظار APT یعنی rf + beta'*premia را می‌دهد. "
            "riskFree پیش‌فرض صفر است.\n"
            "مثال: [beta, info] = apt([0.02; -0.01; 0.015; 0.005; "
            "-0.02; 0.01], [0.01 0.004; -0.005 0.002; 0.008 "
            "-0.003; 0.004 0.001; -0.012 0.005; 0.006 -0.002], "
            "0.001)",
            (-1, 2), "مالی و اقتصادسنجی"),
    }
