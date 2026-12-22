"""Phase 242: fixed-coupon bond price, duration and convexity."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]

    def _scalar(v, name):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) \
                or arr.size != 1:
            raise EvalError(f"bondprice: {name} باید اسکالر عددی حقیقی باشد")
        x = float(np.asarray(arr, dtype=float).ravel()[0])
        if not np.isfinite(x):
            raise EvalError(f"bondprice: {name} نباید نامتناهی باشد")
        return x

    def bondprice(it, a):
        if len(a) not in (4, 5):
            raise EvalError(
                "bondprice چهار یا پنج ورودی می‌خواهد: "
                "bondprice(face, couponRate, yieldRate, years [, freq])")
        face = _scalar(a[0], "face (ارزش اسمی)")
        coupon = _scalar(a[1], "couponRate (نرخ کوپن سالانه)")
        y = _scalar(a[2], "yieldRate (بازده تا سررسید، سالانه)")
        years = _scalar(a[3], "years (سال تا سررسید)")
        freq = _scalar(a[4], "freq (پرداخت در سال)") if len(a) == 5 else 2.0
        if face <= 0:
            raise EvalError("bondprice: ارزش اسمی face باید مثبت باشد")
        if coupon < 0:
            raise EvalError("bondprice: نرخ کوپن نمی‌تواند منفی باشد")
        if years <= 0:
            raise EvalError("bondprice: years باید مثبت باشد")
        if freq != int(freq) or freq < 1 or freq > 365:
            raise EvalError(
                "bondprice: freq شمار پرداخت در سال است (عدد صحیح مثبت، "
                "معمولاً 1 یا 2 یا 4 یا 12)")
        freq = int(freq)
        if y <= -freq:
            raise EvalError(
                "bondprice: بازده yieldRate باید بزرگ‌تر از ‎-freq‎ باشد")
        n_real = years * freq
        n = int(round(n_real))
        if n < 1 or abs(n_real - n) > 1e-9:
            raise EvalError(
                "bondprice: years*freq باید شمار صحیح دوره‌های کوپن باشد؛ "
                "سررسید با تاریخ‌های پرداخت نمی‌خواند")
        periods = np.arange(1, n + 1, dtype=float)
        times = periods / freq
        cash = np.full(n, face * coupon / freq)
        cash[-1] += face
        pv = cash * (1.0 + y / freq) ** (-periods)
        price = float(np.sum(pv))
        if price <= 0:
            raise EvalError("bondprice: قیمت محاسبه‌شده مثبت نیست؛ ورودی‌ها را بنگر")
        macaulay = float(np.sum(times * pv) / price)
        modified = macaulay / (1.0 + y / freq)
        convexity = float(
            np.sum(pv * times * (times + 1.0 / freq))
            / (price * (1.0 + y / freq) ** 2))
        outs = [np.array([[v]]) for v in
                (price, macaulay, modified, convexity)]
        return multi_out(it, outs)

    help_text = (
        "[price, macaulay, modified, convexity] = "
        "bondprice(face, couponRate, yieldRate, years [, freq])\n"
        "قیمت اوراق با کوپن ثابت و دیرش مکالی و تعدیل‌شده (سال) و تحدب "
        "(سال²). نرخ‌ها سالانه‌اند و freq شمار پرداخت کوپن در سال است "
        "(پیش‌فرض 2)؛ years*freq باید عدد صحیح باشد. تسویه درست پس از "
        "پرداخت یک کوپن فرض می‌شود (بهرهٔ انباشته صفر).\n"
        "مثال: [p, d] = bondprice(100, 0.08, 0.06, 5, 2)")
    return {"bondprice": (bondprice, help_text, (-1, 4),
                          "مالی و اقتصادسنجی")}
