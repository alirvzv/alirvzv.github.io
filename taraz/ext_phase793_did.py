"""Phase 793: difference-in-differences (2x2, optional covariates).

[att, stats] = did(y, treat, post[, X])
    OLS of y on a constant, treat, post, treat*post and optional
    covariates X; att is the interaction coefficient.  stats: se/t/p
    of att, the four cell means (means = [control-pre control-post;
    treated-pre treated-post]), the raw 2x2 difference, r2, nobs.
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

    def did(it, a):
        if not 3 <= len(a) <= 4:
            raise EvalError("did سه یا چهار ورودی می‌خواهد: "
                            "[att, stats] = did(y, treat, post, X)")
        y = mat("did", a[0])
        tr = mat("did", a[1])
        po = mat("did", a[2])
        for nm, v in (("y", y), ("treat", tr), ("post", po)):
            if min(v.shape) != 1:
                raise EvalError(f"did: {nm} بردار است")
        y, tr, po = y.ravel(), tr.ravel(), po.ravel()
        n = len(y)
        if len(tr) != n or len(po) != n:
            raise EvalError("did: طول y و treat و post برابر نیست")
        if not np.all((tr == 0) | (tr == 1)):
            raise EvalError("did: treat شاخص گروه درمان و صفر و یک است")
        if not np.all((po == 0) | (po == 1)):
            raise EvalError("did: post شاخص دورهٔ پس از درمان و صفر "
                            "و یک است")
        means = np.empty((2, 2))
        for i in (0, 1):
            for j in (0, 1):
                cell = (tr == i) & (po == j)
                if not np.any(cell):
                    raise EvalError("did: هر چهار خانهٔ گروه×دوره "
                                    "مشاهده می‌خواهد")
                means[i, j] = np.mean(y[cell])
        raw = (means[1, 1] - means[1, 0]) - (means[0, 1] - means[0, 0])
        cols = [np.ones(n), tr, po, tr * po]
        if len(a) >= 4:
            X = mat("did", a[3])
            if X.shape[0] != n:
                raise EvalError("did: شمار سطرهای X و y برابر نیست")
            cols += [X[:, c] for c in range(X.shape[1])]
        D = np.column_stack(cols)
        m = D.shape[1]
        if n <= m:
            raise EvalError("did: مشاهده کم است")
        if np.linalg.matrix_rank(D) < m:
            raise EvalError("did: ستون‌های طراحی وابسته‌اند")
        from scipy import stats as _st
        XtX_inv = np.linalg.inv(D.T @ D)
        b = XtX_inv @ (D.T @ y)
        resid = y - D @ b
        dof = n - m
        sigma2 = float(resid @ resid) / dof
        se = np.sqrt(np.maximum(np.diag(XtX_inv) * sigma2, 0))
        att = float(b[3])
        se_att = float(se[3])
        tstat = att / se_att if se_att > 0 else np.inf
        pval = float(2 * _st.t.sf(abs(tstat), dof))
        tss = float(np.sum((y - y.mean()) ** 2))
        r2 = 1 - float(resid @ resid) / tss if tss > 0 else float("nan")
        stats = StructArray(
            ["se", "t", "p", "means", "raw", "b", "r2", "nobs"],
            [[{"se": np.array([[se_att]]), "t": np.array([[tstat]]),
               "p": np.array([[pval]]), "means": means,
               "raw": np.array([[raw]]), "b": b.reshape(-1, 1),
               "r2": np.array([[r2]]),
               "nobs": np.array([[float(n)]])}]])
        return multi_out(it, [np.array([[att]]), stats])

    return {
        "did": (did,
                "[att, stats] = did(y, treat, post, X)\n"
                "تفاوت در تفاوت‌ها: y بر ثابت و treat و post و "
                "برهم‌کنش treat*post و هم‌متغیرهای اختیاری X رگرس "
                "می‌شود و att ضریب برهم‌کنش است؛ زیر روندهای موازی "
                "اثر متوسط درمان بر درمان‌شدگان است. stats خطای "
                "معیار و p و میانگین چهار خانهٔ گروه×دوره و تفاوت "
                "خام ۲×۲ را دارد؛ بدون X، att همان تفاوت خام است.\n"
                "مثال: [att, stats] = did(1 + double((1:40)' > 20) + "
                "2*double(mod((1:40)', 2) == 0) + "
                "3*double((1:40)' > 20).*double(mod((1:40)', 2) == 0)"
                " + 0.1*sin((1:40)'), double((1:40)' > 20), "
                "double(mod((1:40)', 2) == 0))",
                (4, 2), "مالی و اقتصادسنجی"),
    }
