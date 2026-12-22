"""Phase 512: warranty cost, renewal and pro-rata (warranty).

Weibull lifetimes.  'free' is a renewing free-replacement warranty
(expected claims = renewal function M(W), solved from the renewal
integral equation on a fine grid); 'free1' pays at most one claim;
'prorata' refunds the unused fraction (1-t/W) of the price at the
first failure.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _scalar(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"warranty: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a) or a.size != 1:
            raise EvalError(f"warranty: {what} باید اسکالر حقیقی باشد")
        return float(np.asarray(a, dtype=float).ravel()[0])

    def warranty(it, a):
        if len(a) not in (4, 5):
            raise EvalError(
                "warranty چهار یا پنج ورودی می‌خواهد: "
                "[expectedCost, summary, table] = warranty(beta, eta, "
                "W, cost, mode)")
        beta = _scalar(a[0], "beta (شکل وایبول عمر)")
        eta = _scalar(a[1], "eta (مقیاس وایبول عمر)")
        warr = _scalar(a[2], "W (مدت گارانتی)")
        cost = _scalar(a[3], "cost (هزینهٔ هر تعویض یا قیمت واحد)")
        mode = "free"
        if len(a) == 5:
            mode = H["text_of"](a[4])
            if mode is None or mode.strip().lower() not in (
                    "free", "free1", "prorata"):
                raise EvalError(
                    "warranty: mode باید 'free' (تعویض رایگان "
                    "تجدیدشونده) یا 'free1' (حداکثر یک ادعا) یا "
                    "'prorata' (بازپرداخت تناسبی) باشد")
            mode = mode.strip().lower()
        if not (math.isfinite(beta) and beta > 0):
            raise EvalError("warranty: beta باید مثبت و متناهی باشد")
        if not (math.isfinite(eta) and eta > 0):
            raise EvalError("warranty: eta باید مثبت و متناهی باشد")
        if not (math.isfinite(warr) and warr > 0):
            raise EvalError("warranty: W باید مثبت و متناهی باشد")
        if not (math.isfinite(cost) and cost >= 0):
            raise EvalError("warranty: cost نامنفی و متناهی است")

        def cdf(t):
            return 1.0 - np.exp(-(np.asarray(t, dtype=float) / eta) ** beta)

        # Renewal function on a grid: m = F + f * m (discrete masses).
        n_grid = 4000
        dt = warr / n_grid
        grid = np.linspace(0.0, warr, n_grid + 1)
        f_grid = cdf(grid)
        mass = np.diff(f_grid)               # mass[i] on (i*dt,(i+1)*dt]
        renewal = np.zeros(n_grid + 1)
        for k in range(1, n_grid + 1):
            renewal[k] = f_grid[k] + float(
                mass[:k] @ renewal[k - 1::-1])
        prob_claim = float(f_grid[-1])
        if mode == "free":
            expected_claims = float(renewal[-1])
            expected_cost = cost * expected_claims
        elif mode == "free1":
            expected_claims = prob_claim
            expected_cost = cost * prob_claim
        else:
            # E[(1-T/W) 1{T<W}] = (1/W) int_0^W F(t) dt.
            refund_fraction = float(np.trapz(f_grid, grid) / warr)
            expected_claims = prob_claim
            expected_cost = cost * refund_fraction
        idx = np.linspace(0, n_grid, 41).astype(int)
        table = np.column_stack([grid[idx], f_grid[idx], renewal[idx]])
        fields = ["expectedCost", "expectedClaims", "probClaim",
                  "renewalAtW", "meanLife", "mode"]
        summary = H["StructArray"](fields, [[{
            "expectedCost": np.array([[expected_cost]]),
            "expectedClaims": np.array([[expected_claims]]),
            "probClaim": np.array([[prob_claim]]),
            "renewalAtW": np.array([[float(renewal[-1])]]),
            "meanLife": np.array([[eta * math.gamma(1.0 + 1.0 / beta)]]),
            "mode": mode,
        }]])
        return H["multi_out"](it, [np.array([[expected_cost]]), summary,
                                   table])

    help_text = (
        "[expectedCost, summary, table] = warranty(beta, eta, W, "
        "cost, mode)\n"
        "هزینهٔ مورد انتظار گارانتی هر واحد با عمر وایبول (beta,eta) "
        "و مدت W. mode برابر 'free' تعویض رایگان تجدیدشونده است و "
        "ادعای مورد انتظار تابع تجدید M(W) از معادلهٔ انتگرالی تجدید "
        "روی شبکهٔ ریز حل می‌شود؛ 'free1' حداکثر یک ادعا می‌پردازد و "
        "'prorata' در نخستین خرابی کسر استفاده‌نشدهٔ (1-t/W) قیمت را "
        "برمی‌گرداند. cost هزینهٔ هر تعویض (یا قیمت در prorata) است؛ "
        "summary ادعای مورد انتظار و احتمال دست‌کم یک ادعا و table "
        "ستون‌های [t، F(t)، M(t)] را دارد.\n"
        "مثال: [c, s] = warranty(2, 3000, 1000, 250, 'free')")
    return {"warranty": (warranty, help_text, (-1, 3),
                         "جعبه‌ابزار مهندسی صنایع")}
