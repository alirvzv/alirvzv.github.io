"""Phase 794: regression discontinuity (sharp, local linear).

[tau, stats] = rdd(x, y, cutoff[, h])
    Local-linear WLS with triangular kernel inside bandwidth h
    (default 2.34*sd(x)*n^(-1/5), a rule of thumb -- pass h for a
    data-driven choice).  tau is the jump at the cutoff; stats has
    the HC0 robust se/t/p, counts on each side inside h, and the
    left/right intercepts and slopes at the cutoff.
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

    def rdd(it, a):
        if not 3 <= len(a) <= 4:
            raise EvalError("rdd سه یا چهار ورودی می‌خواهد: "
                            "[tau, stats] = rdd(x, y, cutoff, h)")
        x = mat("rdd", a[0])
        y = mat("rdd", a[1])
        if min(x.shape) != 1 or min(y.shape) != 1:
            raise EvalError("rdd: x و y بردارند")
        x, y = x.ravel(), y.ravel()
        n = len(y)
        if len(x) != n:
            raise EvalError("rdd: طول x و y برابر نیست")
        cutoff = float(H["scalar"](a[2]))
        if not np.isfinite(cutoff):
            raise EvalError("rdd: cutoff عدد متناهی است")
        if len(a) >= 4 and np.asarray(a[3]).size:
            h = float(H["scalar"](a[3]))
            if not np.isfinite(h) or h <= 0:
                raise EvalError("rdd: پهنای باند h مثبت است")
        else:
            sd = float(np.std(x))
            if sd <= 0:
                raise EvalError("rdd: x ثابت است")
            h = 2.34 * sd * n ** (-0.2)
        u = x - cutoff
        inside = np.abs(u) <= h
        nleft = int(np.sum(inside & (u < 0)))
        nright = int(np.sum(inside & (u >= 0)))
        if nleft < 3 or nright < 3:
            raise EvalError(f"rdd: درون پهنای باند مشاهده کم است "
                            f"(چپ {nleft}، راست {nright})؛ h را "
                            "بزرگ‌تر کنید")
        uu, yy = u[inside], y[inside]
        Dd = (uu >= 0).astype(float)
        D = np.column_stack([np.ones(len(uu)), Dd, uu, Dd * uu])
        w = np.maximum(0.0, 1 - np.abs(uu) / h)
        if np.linalg.matrix_rank(D * np.sqrt(w)[:, None]) < 4:
            raise EvalError("rdd: طرح موضعی رتبهٔ ناقص دارد")
        XtWX = (D * w[:, None]).T @ D
        XtWX_inv = np.linalg.inv(XtWX)
        b = XtWX_inv @ ((D * w[:, None]).T @ yy)
        resid = yy - D @ b
        # HC0 sandwich for WLS
        meat = (D * (w ** 2 * resid ** 2)[:, None]).T @ D
        covb = XtWX_inv @ meat @ XtWX_inv
        se = float(np.sqrt(max(covb[1, 1], 0.0)))
        tau = float(b[1])
        from scipy import stats as _st
        tstat = tau / se if se > 0 else np.inf
        pval = float(2 * _st.norm.sf(abs(tstat)))
        stats = StructArray(
            ["se", "t", "p", "h", "nleft", "nright", "interceptleft",
             "interceptright", "slopeleft", "sloperight"],
            [[{"se": np.array([[se]]), "t": np.array([[tstat]]),
               "p": np.array([[pval]]), "h": np.array([[h]]),
               "nleft": np.array([[float(nleft)]]),
               "nright": np.array([[float(nright)]]),
               "interceptleft": np.array([[b[0]]]),
               "interceptright": np.array([[b[0] + b[1]]]),
               "slopeleft": np.array([[b[2]]]),
               "sloperight": np.array([[b[2] + b[3]]])}]])
        return multi_out(it, [np.array([[tau]]), stats])

    return {
        "rdd": (rdd,
                "[tau, stats] = rdd(x, y, cutoff, h)\n"
                "ناپیوستگی رگرسیونی تیز: درون پهنای باند h پیرامون "
                "آستانهٔ cutoff، رگرسیون خطی موضعی با هستهٔ مثلثی و "
                "شیب جدا در دو سو برازش می‌شود و tau پرش در آستانه "
                "است. h پیش‌فرض قاعدهٔ سرانگشتی 2.34*sd(x)*n^(-1/5) "
                "است. stats خطای معیار مقاوم HC0 و شمار مشاهدات دو "
                "سو و عرض از مبدأ و شیب هر سو در آستانه را دارد.\n"
                "مثال: [tau, stats] = rdd(linspace(-1, 1, 101)', "
                "1 + linspace(-1, 1, 101)' + "
                "2*double(linspace(-1, 1, 101)' >= 0), 0, 0.5)",
                (4, 2), "مالی و اقتصادسنجی"),
    }
