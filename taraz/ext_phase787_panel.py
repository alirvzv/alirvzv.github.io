"""Phase 787: panel data -- fixed effects, random effects, Hausman.

[b, stats] = panel(id, time, y, X)
    b is the within (fixed-effects) slope vector.  stats also holds
    the Swamy-Arora random-effects slopes (bre), both standard
    errors, the Hausman chi-square comparing FE with RE (rejection
    means the effects correlate with X and FE is the consistent
    choice), sigma_e, sigma_u and the mean theta.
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
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی ناتهی باشد")
        if np.iscomplexobj(a):
            raise EvalError(f"{name}: داده باید حقیقی باشد")
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: دادهٔ گمشده یا نامتناهی پذیرفته نیست")
        return a

    def panel(it, a):
        if len(a) != 4:
            raise EvalError("panel چهار ورودی می‌خواهد: "
                            "[b, stats] = panel(id, time, y, X)")
        idv = mat("panel", a[0])
        tm = mat("panel", a[1])
        y = mat("panel", a[2])
        X = mat("panel", a[3])
        for nm, v in (("id", idv), ("time", tm), ("y", y)):
            if min(v.shape) != 1:
                raise EvalError(f"panel: {nm} بردار است")
        idv, tm, y = idv.ravel(), tm.ravel(), y.ravel()
        n = len(y)
        if len(idv) != n or len(tm) != n or X.shape[0] != n:
            raise EvalError("panel: طول id و time و y و سطرهای X "
                            "برابر نیست")
        k = X.shape[1]
        groups, inv = np.unique(idv, return_inverse=True)
        N = len(groups)
        if N < 3:
            raise EvalError("panel: دست‌کم سه واحد (گروه) لازم است")
        Ti = np.bincount(inv).astype(float)
        if np.any(Ti < 2):
            raise EvalError("panel: هر واحد دست‌کم دو دوره می‌خواهد")
        if n - N - k <= 0:
            raise EvalError("panel: مشاهده برای درجهٔ آزادی درون‌گروهی "
                            "کم است")
        # group means and within transform
        ybar = np.bincount(inv, y) / Ti
        Xbar = np.column_stack(
            [np.bincount(inv, X[:, c]) / Ti for c in range(k)])
        yw = y - ybar[inv]
        Xw = X - Xbar[inv]
        if np.linalg.matrix_rank(Xw) < k:
            raise EvalError("panel: ستون‌های X درون‌گروهی وابسته‌اند "
                            "(متغیر ثابت در زمان با اثرات ثابت "
                            "شناسایی نمی‌شود)")
        XtXw_inv = np.linalg.inv(Xw.T @ Xw)
        bfe = XtXw_inv @ (Xw.T @ yw)
        resid_w = yw - Xw @ bfe
        sigma_e2 = float(resid_w @ resid_w) / (n - N - k)
        Vfe = sigma_e2 * XtXw_inv
        sefe = np.sqrt(np.maximum(np.diag(Vfe), 0))
        # Swamy-Arora: between regression of group means
        if N - k - 1 <= 0:
            raise EvalError("panel: شمار واحدها برای رگرسیون بین‌گروهی "
                            "کم است")
        Db = np.column_stack([np.ones(N), Xbar])
        if np.linalg.matrix_rank(Db) < k + 1:
            raise EvalError("panel: میانگین‌های گروهی X وابسته‌اند")
        bb, *_ = np.linalg.lstsq(Db, ybar, rcond=None)
        resid_b = ybar - Db @ bb
        sigma_b2 = float(resid_b @ resid_b) / (N - k - 1)
        Tbar = n / N
        sigma_u2 = max(0.0, sigma_b2 - sigma_e2 / Tbar)
        if sigma_e2 <= 0:
            theta_i = np.ones(N)
        else:
            theta_i = 1 - np.sqrt(
                sigma_e2 / (sigma_e2 + Ti * sigma_u2))
        th = theta_i[inv]
        yq = y - th * ybar[inv]
        Xq = np.column_stack([1 - th, X - th[:, None] * Xbar[inv]])
        if np.linalg.matrix_rank(Xq) < k + 1:
            # theta = 1 for all: RE collapses to FE
            bre = bfe.copy()
            sere = sefe.copy()
            Vre = Vfe.copy()
        else:
            XtXq_inv = np.linalg.inv(Xq.T @ Xq)
            bq = XtXq_inv @ (Xq.T @ yq)
            bre = bq[1:]
            Vre = sigma_e2 * XtXq_inv[1:, 1:]
            sere = np.sqrt(np.maximum(np.diag(Vre), 0))
        from scipy import stats as _st
        d = bfe - bre
        Vd = Vfe - Vre
        Vd = (Vd + Vd.T) / 2
        evals, evecs = np.linalg.eigh(Vd)
        tol = 1e-10 * max(1.0, float(np.max(np.abs(evals))))
        keep = evals > tol
        df = int(np.sum(keep))
        if df == 0 or float(d @ d) < 1e-20:
            haus, hausp, df = 0.0, 1.0, max(df, 0)
        else:
            proj = evecs[:, keep].T @ d
            haus = float(np.sum(proj ** 2 / evals[keep]))
            hausp = float(_st.chi2.sf(haus, df))
        stats = StructArray(
            ["bfe", "bre", "sefe", "sere", "hausman", "hausmanp",
             "hausmandf", "sigmae", "sigmau", "theta", "nobs",
             "ngroups"],
            [[{"bfe": bfe.reshape(-1, 1), "bre": bre.reshape(-1, 1),
               "sefe": sefe.reshape(-1, 1),
               "sere": sere.reshape(-1, 1),
               "hausman": np.array([[haus]]),
               "hausmanp": np.array([[hausp]]),
               "hausmandf": np.array([[float(df)]]),
               "sigmae": np.array([[np.sqrt(sigma_e2)]]),
               "sigmau": np.array([[np.sqrt(sigma_u2)]]),
               "theta": np.array([[float(np.mean(theta_i))]]),
               "nobs": np.array([[float(n)]]),
               "ngroups": np.array([[float(N)]])}]])
        return multi_out(it, [bfe.reshape(-1, 1), stats])

    return {
        "panel": (panel,
                  "[b, stats] = panel(id, time, y, X)\n"
                  "دادهٔ تابلویی: b شیب‌های اثرات ثابت (درون‌گروهی) "
                  "است و stats شیب‌های اثرات تصادفی سوامی–آرورا "
                  "(bre)، خطای معیار هر دو، آمارهٔ هاسمن و p آن، "
                  "انحراف معیار جزء ویژه و جزء واحد و میانگین theta "
                  "را دارد. رد هاسمن یعنی اثرات واحد با X همبسته‌اند "
                  "و اثرات ثابت انتخاب سازگار است؛ متغیر ثابت در زمان "
                  "با اثرات ثابت شناسایی نمی‌شود.\n"
                  "مثال: [b, stats] = panel(floor(((1:50)'-1)/5)+1, "
                  "mod((1:50)'-1, 5)+1, sin((1:50)') + "
                  "floor(((1:50)'-1)/5), cos((1:50)'))",
                  (4, 2), "مالی و اقتصادسنجی"),
    }
