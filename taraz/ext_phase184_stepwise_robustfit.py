"""Phase 184: stepwise regression and robust regression.

[b, se, pval, inmodel, stats, nextstep, history] = stepwise(X, y, ...)
    Forward-backward stepwise linear regression with an intercept always
    in the model. A variable enters when its coefficient p-value in the
    augmented model is below PEnter (default 0.05) and leaves when its
    p-value rises above PRemove (default 0.10). b/se/pval have length
    p+1 (intercept first, zeros for excluded variables), inmodel is a
    1-by-p logical row. Name-value options: 'PEnter', 'PRemove',
    'InModel' (initial logical row).
[b, stats] = robustfit(X, y[, wfun, tune, const])
    IRLS M-estimation. wfun in bisquare (default), huber, cauchy, fair,
    logistic, andrews, talwar, welsch, ols; const 'on' (default) adds an
    intercept. stats: s (robust scale), w (final weights), dfe, covb,
    se, t, p, resid.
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
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد")
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی ناتهی باشد")
        if np.iscomplexobj(a):
            raise EvalError(f"{name}: داده باید حقیقی باشد")
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: دادهٔ گمشده یا نامتناهی پذیرفته نیست")
        return a

    def xy(name, a):
        X = mat(name, a[0])
        y = mat(name, a[1])
        if min(y.shape) != 1:
            raise EvalError(f"{name}: y بردار پاسخ است")
        y = y.ravel()
        if X.shape[0] != len(y):
            raise EvalError(f"{name}: شمار سطرهای X و y برابر نیست "
                            f"({X.shape[0]} در برابر {len(y)})")
        return X, y

    def ols(D, y):
        """OLS fit; returns (beta, resid, covb, sigma2, dfe) or None
        when the design is rank deficient / saturated."""
        n, k = D.shape
        if n <= k:
            return None
        beta, *_ = np.linalg.lstsq(D, y, rcond=None)
        if np.linalg.matrix_rank(D) < k:
            return None
        resid = y - D @ beta
        dfe = n - k
        sigma2 = float(resid @ resid) / dfe
        covb = sigma2 * np.linalg.inv(D.T @ D)
        return beta, resid, covb, sigma2, dfe

    def coef_pvals(fit):
        from scipy import stats as _st
        beta, _, covb, _, dfe = fit
        se = np.sqrt(np.maximum(np.diag(covb), 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(se > 0, beta / np.where(se > 0, se, 1), np.inf)
        p = 2 * _st.t.sf(np.abs(t), dfe)
        return se, p

    # -------------------------------------------------------- stepwise
    def stepwise(it, a):
        if len(a) < 2:
            raise EvalError("stepwise دو ورودی می‌خواهد: "
                            "[b, se, pval, inmodel, stats] = stepwise(X, y)")
        X, y = xy("stepwise", a)
        n, p = X.shape
        if n < p + 2:
            raise EvalError("stepwise: مشاهده‌ها برای این شمار متغیر کم‌اند")
        opts = H["name_value"]("stepwise", list(a[2:]),
                               ["PEnter", "PRemove", "InModel"])
        penter = float(H["scalar"](opts["PEnter"])) if "PEnter" in opts else 0.05
        premove = float(H["scalar"](opts["PRemove"])) if "PRemove" in opts else 0.10
        if not (0 < penter < 1 and 0 < premove < 1):
            raise EvalError("stepwise: PEnter و PRemove میان 0 و 1 اند")
        if penter > premove:
            raise EvalError("stepwise: PEnter نباید از PRemove بزرگ‌تر باشد؛ "
                            "وگرنه متغیر بی‌پایان وارد و خارج می‌شود")
        inmodel = np.zeros(p, dtype=bool)
        if "InModel" in opts:
            init = mat("stepwise", opts["InModel"]).ravel()
            if len(init) != p:
                raise EvalError(f"stepwise: InModel باید {p} درایه داشته باشد")
            inmodel = init != 0

        def design(mask):
            return np.column_stack([np.ones(n), X[:, mask]])

        history_in = [inmodel.copy()]
        seen = {tuple(inmodel)}
        for _ in range(10 * p + 10):
            changed = False
            # forward step: best candidate by coefficient p-value
            best_j, best_p = None, np.inf
            for j in range(p):
                if inmodel[j]:
                    continue
                mask = inmodel.copy()
                mask[j] = True
                fit = ols(design(mask), y)
                if fit is None:
                    continue
                _, pv = coef_pvals(fit)
                pos = 1 + int(np.sum(mask[:j]))     # column of x_j
                if pv[pos] < best_p:
                    best_j, best_p = j, pv[pos]
            if best_j is not None and best_p < penter:
                inmodel[best_j] = True
                changed = True
                history_in.append(inmodel.copy())
            # backward step: drop the least significant included variable
            if np.any(inmodel):
                fit = ols(design(inmodel), y)
                if fit is not None:
                    _, pv = coef_pvals(fit)
                    pv_vars = pv[1:]
                    k = int(np.argmax(pv_vars))
                    if pv_vars[k] > premove:
                        j = int(np.flatnonzero(inmodel)[k])
                        inmodel[j] = False
                        changed = True
                        history_in.append(inmodel.copy())
            if not changed or tuple(inmodel) in seen:
                break
            seen.add(tuple(inmodel))

        fit = ols(design(inmodel), y)
        if fit is None:
            raise EvalError("stepwise: مدل نهایی برازش‌پذیر نیست")
        beta, resid, covb, sigma2, dfe = fit
        se_all, p_all = coef_pvals(fit)
        b = np.zeros(p + 1)
        se = np.zeros(p + 1)
        pval = np.ones(p + 1)
        pos = [0] + [1 + j for j in range(p) if inmodel[j]]
        b[pos] = beta
        se[pos] = se_all
        pval[pos] = p_all
        sse = float(resid @ resid)
        ssr = float(np.sum((y - y.mean()) ** 2)) - sse
        dfr = int(np.sum(inmodel))
        from scipy import stats as _st
        if dfr > 0 and sse > 0:
            fstat = (ssr / dfr) / (sse / dfe)
            fp = float(_st.f.sf(fstat, dfr, dfe))
        else:
            fstat, fp = 0.0, 1.0
        stats = StructArray(
            ["dfe", "dfr", "ssr", "sse", "fstat", "pval", "rmse"],
            [[{"dfe": np.array([[float(dfe)]]),
               "dfr": np.array([[float(dfr)]]),
               "ssr": np.array([[ssr]]), "sse": np.array([[sse]]),
               "fstat": np.array([[fstat]]), "pval": np.array([[fp]]),
               "rmse": np.array([[np.sqrt(sigma2)]])}]])
        history = StructArray(
            ["inmodel"],
            [[{"inmodel": np.array(history_in, dtype=float)}]])
        return multi_out(it, [
            b.reshape(-1, 1), se.reshape(-1, 1), pval.reshape(-1, 1),
            inmodel.reshape(1, -1).astype(bool), stats,
            np.array([[0.0]]), history])

    # ------------------------------------------------------- robustfit
    _WFUNS = {   # name: (default tune, psi(u), weight w(u)=psi(u)/u)
        "andrews": (1.339,
                    lambda u: np.sin(u) * (np.abs(u) < np.pi),
                    lambda u: np.where(np.abs(u) < np.pi,
                                       np.sinc(u / np.pi), 0.0)),
        "bisquare": (4.685,
                     lambda u: u * (1 - u ** 2) ** 2 * (np.abs(u) < 1),
                     lambda u: (1 - u ** 2) ** 2 * (np.abs(u) < 1)),
        "cauchy": (2.385,
                   lambda u: u / (1 + u ** 2),
                   lambda u: 1 / (1 + u ** 2)),
        "fair": (1.400,
                 lambda u: u / (1 + np.abs(u)),
                 lambda u: 1 / (1 + np.abs(u))),
        "huber": (1.345,
                  lambda u: np.clip(u, -1, 1),
                  lambda u: np.minimum(1, 1 / np.maximum(np.abs(u), 1e-300))),
        "logistic": (1.205,
                     lambda u: np.tanh(u),
                     lambda u: np.where(u == 0, 1.0, np.tanh(u) / u)),
        "talwar": (2.795,
                   lambda u: u * (np.abs(u) < 1),
                   lambda u: (np.abs(u) < 1).astype(float)),
        "welsch": (2.985,
                   lambda u: u * np.exp(-u ** 2),
                   lambda u: np.exp(-u ** 2)),
    }

    def robustfit(it, a):
        if not 2 <= len(a) <= 5:
            raise EvalError("robustfit دو تا پنج ورودی می‌خواهد: "
                            "[b, stats] = robustfit(X, y, wfun, tune, const)")
        X, y = xy("robustfit", a)
        n, p = X.shape
        wfun = "bisquare"
        if len(a) >= 3 and a[2] is not None:
            t = H["text_of"](a[2])
            if t is None:
                raise EvalError("robustfit: wfun نام تابع وزن است، "
                                "مثل 'bisquare' یا 'huber'")
            wfun = t.strip().lower()
            if wfun != "ols" and wfun not in _WFUNS:
                raise EvalError("robustfit: wfun شناخته نیست؛ گزینه‌ها: "
                                + "، ".join(sorted(_WFUNS) + ["ols"]))
        tune = None
        if len(a) >= 4 and a[3] is not None:
            arr = H["as_array"](a[3])
            if isinstance(arr, np.ndarray) and arr.size:
                tune = float(H["scalar"](a[3]))
                if not np.isfinite(tune) or tune <= 0:
                    raise EvalError("robustfit: tune باید مثبت باشد")
        const = True
        if len(a) >= 5 and a[4] is not None:
            t = H["text_of"](a[4])
            if t is None or t.strip().lower() not in ("on", "off"):
                raise EvalError("robustfit: const یا 'on' است یا 'off'")
            const = t.strip().lower() == "on"
        D = np.column_stack([np.ones(n), X]) if const else X
        k = D.shape[1]
        if n <= k:
            raise EvalError("robustfit: مشاهده‌ها از پارامترها بیشتر باشند")
        fit = ols(D, y)
        if fit is None:
            raise EvalError("robustfit: ستون‌های X وابستهٔ خطی‌اند")
        beta = fit[0]
        if wfun == "ols":
            resid = y - D @ beta
            dfe = n - k
            s = float(np.sqrt(resid @ resid / dfe))
            covb = fit[2]
            w = np.ones(n)
        else:
            tune = tune if tune is not None else _WFUNS[wfun][0]
            psi, wfun_w = _WFUNS[wfun][1], _WFUNS[wfun][2]
            w = np.ones(n)
            s = 0.0
            for _ in range(100):
                resid = y - D @ beta
                mad = np.median(np.abs(resid - np.median(resid)))
                s = mad / 0.6745
                if s <= 0:
                    s = float(np.sqrt(np.mean(resid ** 2))) or 1.0
                # small-sample correction, as in MATLAB's robustfit
                s_adj = s * np.sqrt(n / (n - k))
                u = resid / (tune * s_adj)
                w_new = wfun_w(u)
                sw = np.sqrt(w_new)
                beta_new, *_ = np.linalg.lstsq(D * sw[:, None], y * sw,
                                               rcond=None)
                done = np.max(np.abs(beta_new - beta)) <= \
                    1e-10 * (1 + np.max(np.abs(beta)))
                beta, w = beta_new, w_new
                if done:
                    break
            resid = y - D @ beta
            mad = np.median(np.abs(resid - np.median(resid)))
            s = mad / 0.6745
            if s <= 0:
                s = float(np.sqrt(np.mean(resid ** 2))) or 1.0
            s_adj = s * np.sqrt(n / (n - k))
            u = resid / (tune * s_adj)
            # M-estimator sandwich covariance:
            # A = sum psi'(u) x x' / (tune*s), B = sum psi(u)^2 x x'
            h = 1e-6
            dpsi = (psi(u + h) - psi(u - h)) / (2 * h)
            A_mat = (D * dpsi[:, None]).T @ D / (tune * s_adj)
            B_mat = (D * (psi(u) ** 2)[:, None]).T @ D
            try:
                A_inv = np.linalg.inv(A_mat)
                covb = A_inv @ B_mat @ A_inv
            except np.linalg.LinAlgError:
                covb = s_adj ** 2 * np.linalg.pinv((D * w[:, None]).T @ D)
            dfe = n - k
        se = np.sqrt(np.maximum(np.diag(covb), 0))
        from scipy import stats as _st
        with np.errstate(divide="ignore", invalid="ignore"):
            tstat = np.where(se > 0, beta / np.where(se > 0, se, 1), np.inf)
        pval = 2 * _st.t.sf(np.abs(tstat), dfe)
        stats = StructArray(
            ["s", "w", "dfe", "covb", "se", "t", "p", "resid"],
            [[{"s": np.array([[float(s)]]),
               "w": w.reshape(-1, 1),
               "dfe": np.array([[float(dfe)]]),
               "covb": covb,
               "se": se.reshape(-1, 1),
               "t": tstat.reshape(-1, 1),
               "p": pval.reshape(-1, 1),
               "resid": resid.reshape(-1, 1)}]])
        return multi_out(it, [beta.reshape(-1, 1), stats])

    cat = "آمار و احتمال"
    return {
        "stepwise": (stepwise,
                     "[b, se, pval, inmodel, stats] = stepwise(X, y)\n"
                     "رگرسیون خطی گام‌به‌گام پیش‌رو-پس‌رو با عرض از مبدأ "
                     "همیشه حاضر؛ متغیر با p کمتر از PEnter (پیش‌فرض 0.05) "
                     "وارد و با p بیشتر از PRemove (پیش‌فرض 0.10) خارج "
                     "می‌شود. b و se و pval طول p+1 دارند و inmodel "
                     "متغیرهای برگزیده را نشان می‌دهد.\n"
                     "مثال: [b, se, pval, inmodel] = stepwise([(1:20)', mod((1:20)', 3)], 1 + 2*(1:20)' + 0.01*sin((1:20)'))",
                     (6, 7), cat),
        "robustfit": (robustfit,
                      "[b, stats] = robustfit(X, y, wfun, tune, const)\n"
                      "رگرسیون مقاوم M با IRLS؛ wfun پیش‌فرض 'bisquare' "
                      "است (huber و cauchy و fair و logistic و andrews و "
                      "talwar و welsch و ols هم هست) و const='off' عرض از "
                      "مبدأ را برمی‌دارد. stats وزن‌ها، مقیاس مقاوم s، "
                      "خطای معیار و p را دارد.\n"
                      "مثال: [b, stats] = robustfit((1:10)', [3; 5; 7; 9; 11; 13; 15; 17; 19; 100])",
                      (5, 2), cat),
    }
