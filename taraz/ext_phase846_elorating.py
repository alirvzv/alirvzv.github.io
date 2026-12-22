"""Phase 846: elorating -- sequential Elo rating updates.

Matches are processed in order: expected score of player i
against j is 1/(1+10^(-(Ri-Rj+homeAdv)/400)) and both ratings
move by K*(score-expected), so the total rating pool is exactly
conserved.  info carries the full rating history, the expected
scores that were used, win/draw/loss counts, the final pairwise
win-probability matrix and each player's performance rating
(the rating at which their expected score equals their actual
score, found by bisection; NaN for a perfect or zero score).
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, name):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"elorating: {name} بردار عددی است") \
                from None
        if arr.size == 0 or min(arr.shape) != 1:
            raise EvalError(f"elorating: {name} بردار ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"elorating: {name} عدد متناهی می‌خواهد")
        return [float(x) for x in arr.ravel()]

    def elorating(it, a):
        if not 2 <= len(a) <= 4:
            raise EvalError(
                "elorating دو تا چهار ورودی می‌خواهد: "
                "[ratings, info] = elorating(ratings0, matches, K, "
                "homeAdv) که matches سطرهای [i j score] است")
        ratings = vec(a[0], "رتبه‌های آغازین")
        n = len(ratings)
        if n < 2 or n > 10000:
            raise EvalError("elorating: شمار بازیکنان میان ۲ و "
                            "۱۰۰۰۰ است")
        try:
            m = np.asarray(H["as_array"](a[1]), dtype=float)
        except Exception:
            raise EvalError("elorating: matches ماتریس عددی است") \
                from None
        if m.ndim != 2 or m.shape[1] != 3 or m.shape[0] == 0:
            raise EvalError("elorating: matches ماتریس Mx3 با "
                            "سطرهای [i j score] است")
        if m.shape[0] > 1000000:
            raise EvalError("elorating: بیش از یک میلیون مسابقه "
                            "پذیرفته نمی‌شود")
        K = 32.0
        home = 0.0
        for idx, name in ((2, "K"), (3, "homeAdv")):
            if len(a) > idx:
                try:
                    val = float(H["scalar"](a[idx]))
                except Exception:
                    raise EvalError(f"elorating: {name} عدد اسکالر "
                                    "است") from None
                if not math.isfinite(val):
                    raise EvalError(f"elorating: {name} متناهی است")
                if idx == 2:
                    K = val
                else:
                    home = val
        if K <= 0:
            raise EvalError("elorating: K باید مثبت باشد")
        history = [list(ratings)]
        expected = []
        wdl = [[0, 0, 0] for _ in range(n)]
        opp_ratings = [[] for _ in range(n)]
        scores = [[] for _ in range(n)]
        for row in m:
            i, j, s = float(row[0]), float(row[1]), float(row[2])
            if i != int(i) or j != int(j) or not 1 <= i <= n \
                    or not 1 <= j <= n or i == j:
                raise EvalError(
                    "elorating: اندیس بازیکنان در matches عدد صحیح "
                    "میان ۱ و شمار بازیکنان و i نابرابر j است")
            if s not in (0.0, 0.5, 1.0):
                raise EvalError("elorating: score یکی از ۰ (باخت)، "
                                "۰٫۵ (مساوی) و ۱ (برد) است")
            i, j = int(i) - 1, int(j) - 1
            e = 1.0 / (1.0 + 10.0 ** (-(ratings[i] - ratings[j]
                                          + home) / 400.0))
            expected.append(e)
            opp_ratings[i].append(ratings[j] - home)
            opp_ratings[j].append(ratings[i] + home)
            scores[i].append(s)
            scores[j].append(1.0 - s)
            delta = K * (s - e)
            ratings[i] += delta
            ratings[j] -= delta
            if s == 1.0:
                wdl[i][0] += 1
                wdl[j][2] += 1
            elif s == 0.0:
                wdl[i][2] += 1
                wdl[j][0] += 1
            else:
                wdl[i][1] += 1
                wdl[j][1] += 1
            history.append(list(ratings))
        winprob = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                winprob[i, j] = 1.0 / (1.0 + 10.0 ** (
                    -(ratings[i] - ratings[j]) / 400.0))
        perf = []
        for i in range(n):
            if not scores[i] or sum(scores[i]) in (0.0,
                                                   float(len(scores[i]))):
                perf.append(float("nan"))
                continue
            target = sum(scores[i])
            lo, hi = -4000.0, 8000.0
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                got = sum(1.0 / (1.0 + 10.0 ** (-(mid - r) / 400.0))
                          for r in opp_ratings[i])
                if got < target:
                    lo = mid
                else:
                    hi = mid
            perf.append(0.5 * (lo + hi))
        fields = ["history", "expectedScores", "winsDrawsLosses",
                  "winProb", "performanceRating", "gamesPlayed",
                  "K", "homeAdvantage", "poolChange"]
        info = StructArray(fields, [[{
            "history": np.array(history, dtype=float),
            "expectedScores": np.array([expected], dtype=float),
            "winsDrawsLosses": np.array(wdl, dtype=float),
            "winProb": winprob,
            "performanceRating": np.array([perf], dtype=float),
            "gamesPlayed": np.array(
                [[sum(w) for w in wdl]], dtype=float),
            "K": num(K),
            "homeAdvantage": num(home),
            "poolChange": num(sum(ratings) - sum(history[0])),
        }]])
        return multi_out(it, [np.array([ratings], dtype=float), info])

    return {"elorating": (
        elorating,
        "[ratings, info] = elorating(ratings0, matches, K, homeAdv)\n"
        "رتبه‌بندی Elo ترتیبی: matches سطرهای [i j score] است که "
        "score امتیاز بازیکن i (۱ برد، ۰٫۵ مساوی، ۰ باخت) است؛ "
        "امتیاز مورد انتظار 1/(1+10^(-(Ri-Rj+homeAdv)/400)) و هر "
        "دو رتبه به اندازهٔ K*(score-expected) جابه‌جا می‌شوند، پس "
        "مجموع رتبه‌ها دقیقاً پایسته است. K پیش‌فرض ۳۲ و homeAdv "
        "پیش‌فرض صفر است. info تاریخچهٔ کامل رتبه‌ها، امتیازهای "
        "مورد انتظار به‌کاررفته، شمار برد/مساوی/باخت، ماتریس "
        "احتمال برد نهایی هر زوج و رتبهٔ عملکرد هر بازیکن (رتبه‌ای "
        "که امتیاز مورد انتظارش برابر امتیاز واقعی شود) را می‌دهد.\n"
        "مثال: [ratings, info] = elorating([1500 1500 1600], "
        "[1 2 1; 3 1 0.5; 2 3 0], 32)",
        (-1, 2), "ورزش و بازی")}
