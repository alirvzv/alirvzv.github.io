"""Phase 852: poissongoals -- Poisson goals, Dixon-Coles model.

prob(h+1,a+1) = P(home scores h, away scores a) for independent
Poissons with means lambdaHome/lambdaAway, corrected on the four
low scores by the Dixon-Coles tau factors with dependence rho
(rho<0 lifts 0-0 and 1-1 and lowers 1-0 and 0-1, as in real
football data) and renormalised on the truncated grid.  info
gives home/draw/away probabilities, over-2.5, both-teams-to-score,
expected points and the most likely score.  With 'fit' and a
match matrix [home away homeGoals awayGoals], attack/defence
strengths and home advantage are fitted by Poisson maximum
likelihood (log-linear, mean attack constrained to zero) and
returned as [attack defence] per team.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def scalar_arg(v, name):
        try:
            x = float(H["scalar"](v))
        except Exception:
            raise EvalError(f"poissongoals: {name} عدد اسکالر "
                            "است") from None
        if not math.isfinite(x):
            raise EvalError(f"poissongoals: {name} متناهی است")
        return x

    def fit_mode(a):
        if len(a) != 2:
            raise EvalError("poissongoals: شیوهٔ برازش دو ورودی "
                            "می‌خواهد: [strength, info] = "
                            "poissongoals('fit', matches)")
        try:
            m = np.asarray(H["as_array"](a[1]), dtype=float)
        except Exception:
            raise EvalError("poissongoals: matches ماتریس عددی "
                            "است") from None
        if m.ndim != 2 or m.shape[1] != 4 or m.shape[0] < 4:
            raise EvalError(
                "poissongoals: matches ماتریس Mx4 با سطرهای "
                "[home away homeGoals awayGoals] و دست‌کم ۴ سطر "
                "است")
        if m.shape[0] > 100000:
            raise EvalError("poissongoals: بیش از صد هزار مسابقه "
                            "پذیرفته نمی‌شود")
        home = m[:, 0]
        away = m[:, 1]
        hg, ag = m[:, 2], m[:, 3]
        for col, name in ((home, "میزبان"), (away, "مهمان")):
            if np.any(col != np.round(col)) or col.min() < 1:
                raise EvalError(f"poissongoals: اندیس {name} عدد "
                                "صحیح مثبت است")
        if np.any(home == away):
            raise EvalError("poissongoals: میزبان و مهمان متفاوت "
                            "هستند")
        for col in (hg, ag):
            if np.any(col != np.round(col)) or col.min() < 0 \
                    or col.max() > 30:
                raise EvalError("poissongoals: گل‌ها عدد صحیح "
                                "میان ۰ و ۳۰ هستند")
        n = int(max(home.max(), away.max()))
        if n < 2 or n > 200:
            raise EvalError("poissongoals: شمار تیم‌ها میان ۲ و "
                            "۲۰۰ است")
        hi = home.astype(int) - 1
        ai = away.astype(int) - 1
        # Parameters: attack[n], defence[n], homeAdv, intercept.
        # lambda_home = exp(c + homeAdv + att[h] - def[a]).
        from scipy.optimize import minimize

        def nll(p):
            att = p[:n] - p[:n].mean()
            dfn = p[n:2 * n]
            lh = np.exp(np.clip(p[2 * n + 1] + p[2 * n] + att[hi]
                                - dfn[ai], -20, 20))
            la = np.exp(np.clip(p[2 * n + 1] + att[ai] - dfn[hi],
                                -20, 20))
            val = np.sum(lh - hg * np.log(lh)
                         + la - ag * np.log(la))
            return val + 1e-6 * np.sum(p * p)

        res = minimize(nll, np.zeros(2 * n + 2), method="BFGS",
                       options={"maxiter": 2000})
        p = res.x
        att = p[:n] - p[:n].mean()
        dfn = p[n:2 * n]
        # Centre defence too, folding the shift into intercept.
        shift = dfn.mean()
        dfn = dfn - shift
        intercept = p[2 * n + 1] + shift
        strength = np.column_stack([att, dfn])
        fields = ["attack", "defence", "homeAdvantage",
                  "intercept", "logLikelihood", "nTeams",
                  "matchesUsed", "converged"]
        info = StructArray(fields, [[{
            "attack": np.array([att], dtype=float),
            "defence": np.array([dfn], dtype=float),
            "homeAdvantage": num(p[2 * n]),
            "intercept": num(intercept),
            "logLikelihood": num(-res.fun),
            "nTeams": num(n),
            "matchesUsed": num(m.shape[0]),
            "converged": num(1 if res.success else 0),
        }]])
        return strength, info

    def poissongoals(it, a):
        if a and H["text_of"](a[0]) is not None:
            if H["text_of"](a[0]).strip().lower() != "fit":
                raise EvalError("poissongoals: تنها گزینهٔ متنی "
                                "'fit' است")
            strength, info = fit_mode(a)
            return multi_out(it, [strength, info])
        if not 2 <= len(a) <= 4:
            raise EvalError(
                "poissongoals دو تا چهار ورودی می‌خواهد: "
                "[prob, info] = poissongoals(lambdaHome, "
                "lambdaAway, rho, maxGoals)")
        lh = scalar_arg(a[0], "lambdaHome")
        la = scalar_arg(a[1], "lambdaAway")
        if not 0 < lh <= 20 or not 0 < la <= 20:
            raise EvalError("poissongoals: هر lambda میان ۰ و ۲۰ "
                            "است")
        rho = scalar_arg(a[2], "rho") if len(a) > 2 else 0.0
        if not -0.5 <= rho <= 0.5:
            raise EvalError("poissongoals: rho میان -۰٫۵ و ۰٫۵ "
                            "است")
        maxg = 10
        if len(a) > 3:
            maxg = scalar_arg(a[3], "maxGoals")
            if maxg != int(maxg) or not 2 <= maxg <= 30:
                raise EvalError("poissongoals: maxGoals عدد صحیح "
                                "میان ۲ و ۳۰ است")
            maxg = int(maxg)
        ph = [math.exp(-lh) * lh ** k / math.factorial(k)
              for k in range(maxg + 1)]
        pa = [math.exp(-la) * la ** k / math.factorial(k)
              for k in range(maxg + 1)]
        prob = np.outer(ph, pa)
        tau = {(0, 0): 1 - lh * la * rho, (0, 1): 1 + lh * rho,
               (1, 0): 1 + la * rho, (1, 1): 1 - rho}
        for (h, aw), t in tau.items():
            if t < 0:
                raise EvalError(
                    "poissongoals: این rho با این lambdaها "
                    "احتمال منفی می‌سازد؛ |rho| را کمتر کنید")
            prob[h, aw] *= t
        prob /= prob.sum()
        home_win = float(np.sum(np.tril(prob, -1)))
        draw = float(np.trace(prob))
        away_win = float(np.sum(np.triu(prob, 1)))
        over25 = float(sum(prob[h, aw] for h in range(maxg + 1)
                           for aw in range(maxg + 1)
                           if h + aw >= 3))
        btts = float(1 - prob[0, :].sum() - prob[:, 0].sum()
                     + prob[0, 0])
        idx = np.unravel_index(int(np.argmax(prob)), prob.shape)
        fields = ["homeWin", "draw", "awayWin", "over25", "btts",
                  "expectedPointsHome", "expectedPointsAway",
                  "mostLikelyScore", "mostLikelyProb", "lambdaHome",
                  "lambdaAway", "rho"]
        info = StructArray(fields, [[{
            "homeWin": num(home_win),
            "draw": num(draw),
            "awayWin": num(away_win),
            "over25": num(over25),
            "btts": num(btts),
            "expectedPointsHome": num(3 * home_win + draw),
            "expectedPointsAway": num(3 * away_win + draw),
            "mostLikelyScore": np.array(
                [[idx[0], idx[1]]], dtype=float),
            "mostLikelyProb": num(prob[idx]),
            "lambdaHome": num(lh),
            "lambdaAway": num(la),
            "rho": num(rho),
        }]])
        return multi_out(it, [prob, info])

    return {"poissongoals": (
        poissongoals,
        "[prob, info] = poissongoals(lambdaHome, lambdaAway, rho, "
        "maxGoals)  یا  [strength, info] = poissongoals('fit', "
        "matches)\n"
        "مدل گل پواسون با تصحیح دیکسون–کولز: prob(h+1,a+1) "
        "احتمال نتیجهٔ h-a است برای دو پواسون مستقل با میانگین "
        "lambdaHome و lambdaAway که چهار نتیجهٔ کم‌گل با عامل "
        "tau وابستگی rho تصحیح می‌شوند (rho منفی، چنان‌که در "
        "دادهٔ واقعی فوتبال است، ۰-۰ و ۱-۱ را بالا و ۱-۰ و ۰-۱ "
        "را پایین می‌آورد) و شبکه بریده بازنرمال می‌شود. info "
        "احتمال برد میزبان/مساوی/مهمان، بالای ۲٫۵ گل، گل‌زدن هر "
        "دو تیم، امتیاز مورد انتظار و محتمل‌ترین نتیجه را "
        "می‌دهد. با 'fit' و ماتریس مسابقات [home away homeGoals "
        "awayGoals] قدرت حمله و دفاع هر تیم و مزیت میزبانی با "
        "بیشینهٔ درست‌نمایی پواسون برازش و strength به صورت "
        "[attack defence] برگردانده می‌شود.\n"
        "مثال: [prob, info] = poissongoals(1.6, 1.1, -0.08)",
        (-1, 2), "ورزش و بازی")}
