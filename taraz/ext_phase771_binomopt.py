"""Phase 771: binomopt -- Cox-Ross-Rubinstein binomial option pricing.

European and American calls/puts on a recombining CRR tree with
u = exp(sigma*sqrt(dt)), d = 1/u and risk-neutral probability
p = (exp((r-q)*dt) - d)/(u - d).  Backward induction is vectorised
per step; American exercise is checked at every node.  info carries
u, d, p, the root delta hedge ratio and the European price of the
same contract so the early-exercise premium is explicit.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def scalar(v, name):
        try:
            x = float(H["scalar"](v))
        except (EvalError, TypeError, ValueError):
            raise EvalError(f"binomopt: {name} اسکالر عددی است") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"binomopt: {name} متناهی است")
        return x

    def binomopt(it, a):
        if not 5 <= len(a) <= 9:
            raise EvalError(
                "binomopt پنج تا نه ورودی می‌خواهد: [price, info] = "
                "binomopt(S, K, T, r, sigma, 'call', 'american', N, q)")
        S = scalar(a[0], "S قیمت دارایی پایه")
        K = scalar(a[1], "K قیمت اعمال")
        T = scalar(a[2], "T زمان تا سررسید (سال)")
        r = scalar(a[3], "r نرخ بدون ریسک")
        sigma = scalar(a[4], "sigma نوسان")
        kind, style, steps, q = "call", "european", 200, 0.0
        seen_q = False
        for v in a[5:]:
            t = H["text_of"](v)
            if t is not None:
                t = t.strip().lower()
                if t in ("call", "put"):
                    kind = t
                elif t in ("european", "american"):
                    style = t
                else:
                    raise EvalError(
                        "binomopt: گزینهٔ متنی 'call' یا 'put' یا "
                        "'european' یا 'american' است")
            else:
                x = scalar(v, "N یا q")
                if not seen_q and x == int(x) and x >= 1:
                    steps = int(x)
                    seen_q = True
                else:
                    q = x
        if S <= 0 or K <= 0:
            raise EvalError("binomopt: S و K مثبت‌اند")
        if T <= 0:
            raise EvalError("binomopt: T مثبت است (سال)")
        if sigma <= 0:
            raise EvalError("binomopt: sigma مثبت است")
        if steps > 5000:
            raise EvalError("binomopt: N حداکثر ۵۰۰۰ گام است")
        dt = T / steps
        u = math.exp(sigma * math.sqrt(dt))
        d = 1.0 / u
        growth = math.exp((r - q) * dt)
        p = (growth - d) / (u - d)
        if not 0.0 < p < 1.0:
            raise EvalError(
                "binomopt: احتمال خنثی‌ریسک بیرون (۰,۱) افتاد؛ "
                "N را بیشتر کنید")
        disc = math.exp(-r * dt)
        j = np.arange(steps + 1)
        spots = S * u ** (2 * j - steps)
        if kind == "call":
            values = np.maximum(spots - K, 0.0)
        else:
            values = np.maximum(K - spots, 0.0)
        european = None
        delta = 0.0
        for step in range(steps, 0, -1):
            values = disc * (p * values[1:] + (1.0 - p) * values[:-1])
            if style == "american":
                jj = np.arange(step)
                node_spots = S * u ** (2 * jj - (step - 1))
                if kind == "call":
                    exercise = np.maximum(node_spots - K, 0.0)
                else:
                    exercise = np.maximum(K - node_spots, 0.0)
                values = np.maximum(values, exercise)
            if step == 2:
                # values now sit on the one-step nodes S*d, S*u.
                delta = float((values[1] - values[0])
                              / (S * u - S * d))
        price = float(values[0])
        if steps == 1:
            j1 = np.array([0.0, 1.0])
            spots1 = S * u ** (2 * j1 - 1)
            pay = (np.maximum(spots1 - K, 0.0) if kind == "call"
                   else np.maximum(K - spots1, 0.0))
            delta = float((pay[1] - pay[0]) / (S * u - S * d))
        if style == "american":
            # European twin on the same tree for the premium.
            vals = (np.maximum(spots - K, 0.0) if kind == "call"
                    else np.maximum(K - spots, 0.0))
            for _ in range(steps):
                vals = disc * (p * vals[1:] + (1.0 - p) * vals[:-1])
            european = float(vals[0])
        else:
            european = price
        fields = ["u", "d", "riskNeutralProb", "dt", "steps",
                  "delta", "europeanPrice", "earlyExercisePremium",
                  "kind", "style"]
        row = {
            "u": num(u), "d": num(d), "riskNeutralProb": num(p),
            "dt": num(dt), "steps": num(steps), "delta": num(delta),
            "europeanPrice": num(european),
            "earlyExercisePremium": num(price - european),
            "kind": kind, "style": style,
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(price), info])

    return {
        "binomopt": (
            binomopt,
            "[price, info] = binomopt(S, K, T, r, sigma, 'call', "
            "'american', N, q)\n"
            "قیمت اختیار با درخت دوجمله‌ای کاکس–راس–رابینشتاین: "
            "u = exp(sigma*sqrt(dt)) و d = 1/u و احتمال خنثی‌ریسک "
            "p = (exp((r-q)*dt)-d)/(u-d)؛ پس‌روی از سررسید با "
            "بررسی اعمال زودهنگام در هر گره برای سبک آمریکایی. "
            "پیش‌فرض‌ها: 'call'، اروپایی، N=200 گام و q=0 بازده "
            "سود. info ضرایب u و d و p، دلتای پوشش در ریشه، قیمت "
            "اروپایی همان قرارداد و صرف اعمال زودهنگام را می‌دهد.\n"
            "مثال: [price, info] = binomopt(100, 100, 1, 0.05, "
            "0.2, 'put', 'american', 500)",
            (-1, 2), "مالی و اقتصادسنجی"),
    }
