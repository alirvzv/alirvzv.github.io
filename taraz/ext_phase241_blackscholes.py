"""Phase 241: Black-Scholes European option price and Greeks."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    multi_out = H["multi_out"]

    def _num(v, name):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError(f"blackscholes: {name} باید ماتریس عددی حقیقی باشد")
        arr = np.asarray(arr, dtype=float)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            raise EvalError(f"blackscholes: {name} نباید تهی یا نامتناهی باشد")
        return arr

    def _norm_cdf(x):
        from math import erf, sqrt
        return 0.5 * (1.0 + np.vectorize(erf)(x / sqrt(2.0)))

    def blackscholes(it, a):
        if len(a) not in (5, 6):
            raise EvalError(
                "blackscholes پنج یا شش ورودی می‌خواهد: "
                "blackscholes(S, K, T, r, sigma [, 'call'|'put'])")
        S = _num(a[0], "S (قیمت دارایی پایه)")
        K = _num(a[1], "K (قیمت اعمال)")
        T = _num(a[2], "T (زمان تا سررسید، سال)")
        r = _num(a[3], "r (نرخ بدون ریسک)")
        sigma = _num(a[4], "sigma (نوسان)")
        kind = "call"
        if len(a) == 6:
            t = text_of(a[5])
            if t is None or t.strip().lower() not in ("call", "put"):
                raise EvalError(
                    "blackscholes: نوع اختیار 'call' یا 'put' است")
            kind = t.strip().lower()
        if np.any(S <= 0):
            raise EvalError("blackscholes: قیمت دارایی پایه S باید مثبت باشد")
        if np.any(K <= 0):
            raise EvalError("blackscholes: قیمت اعمال K باید مثبت باشد")
        if np.any(T < 0):
            raise EvalError("blackscholes: زمان تا سررسید T نمی‌تواند منفی باشد")
        if np.any(sigma < 0):
            raise EvalError("blackscholes: نوسان sigma نمی‌تواند منفی باشد")
        try:
            S, K, T, r, sigma = np.broadcast_arrays(S, K, T, r, sigma)
        except ValueError:
            raise EvalError(
                "blackscholes: ابعاد ورودی‌ها باید سازگار (اسکالر یا هم‌اندازه) باشند") from None
        S = S.astype(float); K = K.astype(float); T = T.astype(float)
        r = r.astype(float); sigma = sigma.astype(float)
        disc = np.exp(-r * T)
        price = np.empty_like(S)
        delta = np.empty_like(S)
        gamma = np.zeros_like(S)
        vega = np.zeros_like(S)
        theta = np.zeros_like(S)
        rho = np.empty_like(S)
        sign = 1.0 if kind == "call" else -1.0
        live = (T > 0) & (sigma > 0)
        if np.any(live):
            s, k, t, rr, sg = S[live], K[live], T[live], r[live], sigma[live]
            sq = sg * np.sqrt(t)
            d1 = (np.log(s / k) + (rr + 0.5 * sg ** 2) * t) / sq
            d2 = d1 - sq
            nd1 = _norm_cdf(sign * d1)
            nd2 = _norm_cdf(sign * d2)
            pdf = np.exp(-0.5 * d1 ** 2) / np.sqrt(2.0 * np.pi)
            price[live] = sign * (s * _norm_cdf(sign * d1)
                                  - k * np.exp(-rr * t) * _norm_cdf(sign * d2)) \
                if kind == "call" else \
                k * np.exp(-rr * t) * _norm_cdf(-d2) - s * _norm_cdf(-d1)
            delta[live] = _norm_cdf(d1) if kind == "call" else _norm_cdf(d1) - 1.0
            gamma[live] = pdf / (s * sq)
            vega[live] = s * pdf * np.sqrt(t)
            theta[live] = (-s * pdf * sg / (2.0 * np.sqrt(t))
                           - sign * rr * k * np.exp(-rr * t) * nd2)
            rho[live] = sign * k * t * np.exp(-rr * t) * nd2
        dead = ~live
        if np.any(dead):
            # T == 0: intrinsic value. sigma == 0, T > 0: discounted
            # intrinsic value of the certain forward payoff.
            fwd_pay = sign * (S[dead] - K[dead] * disc[dead])
            price[dead] = np.maximum(fwd_pay, 0.0)
            itm = fwd_pay > 0
            delta[dead] = sign * itm.astype(float)
            rho[dead] = np.where(itm, sign * K[dead] * T[dead] * disc[dead], 0.0)
            theta[dead] = np.where(
                itm & (T[dead] > 0),
                -sign * r[dead] * K[dead] * disc[dead], 0.0)
        outs = [np.atleast_2d(x) for x in
                (price, delta, gamma, vega, theta, rho)]
        return multi_out(it, outs)

    help_text = (
        "[price, delta, gamma, vega, theta, rho] = "
        "blackscholes(S, K, T, r, sigma [, 'call'|'put'])\n"
        "قیمت اختیار اروپایی بلک–شولز و یونانی‌های آن: دلتا، گاما، وگا "
        "(به‌ازای تغییر ۱ واحدی نوسان)، تتا (سالانه) و رو (به‌ازای تغییر "
        "۱ واحدی نرخ). T بر حسب سال است و ورودی‌ها می‌توانند اسکالر یا "
        "هم‌اندازه باشند. در T=0 ارزش ذاتی و در sigma=0 ارزش ذاتی تنزیل‌شده "
        "برمی‌گردد.\n"
        "مثال: [p, d] = blackscholes(100, 100, 1, 0.05, 0.2, 'call')")
    return {"blackscholes": (blackscholes, help_text, (-1, 6),
                             "مالی و اقتصادسنجی")}
