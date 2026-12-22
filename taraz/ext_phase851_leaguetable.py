"""Phase 851: leaguetable -- league standings with tie-breaks.

Matches are rows [home away homeGoals awayGoals].  Ranking:
points, then head-to-head mini-league among the tied teams
(points, goal difference, goals for, applied recursively to
still-tied subgroups), then overall goal difference, goals for,
wins and team number.  This is the UEFA-style order, where a
team can finish above another with a worse overall goal
difference by having won the direct encounter.  table rows are
[team played won drawn lost goalsFor goalsAgainst goalDiff
points] in rank order; info gives the order, the head-to-head
points matrix and the mini-league points used at the top level.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def leaguetable(it, a):
        if not 2 <= len(a) <= 4:
            raise EvalError(
                "leaguetable دو تا چهار ورودی می‌خواهد: "
                "[table, info] = leaguetable(matches, nTeams, "
                "pointsWin, pointsDraw) که matches سطرهای "
                "[home away homeGoals awayGoals] است")
        try:
            n = float(H["scalar"](a[1]))
        except Exception:
            raise EvalError("leaguetable: nTeams عدد صحیح است") \
                from None
        if n != int(n) or not 2 <= n <= 1000:
            raise EvalError("leaguetable: nTeams عدد صحیح میان ۲ و "
                            "۱۰۰۰ است")
        n = int(n)
        pw, pd = 3.0, 1.0
        for idx in (2, 3):
            if len(a) > idx:
                try:
                    val = float(H["scalar"](a[idx]))
                except Exception:
                    raise EvalError("leaguetable: امتیازها عدد "
                                    "اسکالرند") from None
                if not math.isfinite(val) or val < 0:
                    raise EvalError("leaguetable: امتیازها نامنفی "
                                    "و متناهی‌اند")
                if idx == 2:
                    pw = val
                else:
                    pd = val
        if pw <= pd:
            raise EvalError("leaguetable: امتیاز برد باید از "
                            "امتیاز مساوی بیشتر باشد")
        try:
            m = np.asarray(H["as_array"](a[0]), dtype=float)
        except Exception:
            raise EvalError("leaguetable: matches ماتریس عددی "
                            "است") from None
        if m.size == 0:
            matches = []
        else:
            if m.ndim != 2 or m.shape[1] != 4:
                raise EvalError(
                    "leaguetable: matches ماتریس Mx4 با سطرهای "
                    "[home away homeGoals awayGoals] است")
            if m.shape[0] > 1000000:
                raise EvalError("leaguetable: بیش از یک میلیون "
                                "مسابقه پذیرفته نمی‌شود")
            matches = []
            for row in m:
                h, aw, hg, ag = (float(row[0]), float(row[1]),
                                 float(row[2]), float(row[3]))
                if h != int(h) or aw != int(aw) \
                        or not 1 <= h <= n or not 1 <= aw <= n \
                        or h == aw:
                    raise EvalError(
                        "leaguetable: اندیس تیم‌ها عدد صحیح میان ۱ "
                        "و nTeams و میزبان نابرابر مهمان است")
                if hg != int(hg) or ag != int(ag) \
                        or hg < 0 or ag < 0 or hg > 100 or ag > 100:
                    raise EvalError("leaguetable: گل‌ها عدد صحیح "
                                    "میان ۰ و ۱۰۰ هستند")
                matches.append((int(h) - 1, int(aw) - 1,
                                int(hg), int(ag)))
        # stats[t] = [P W D L GF GA Pts]
        stats = [[0] * 7 for _ in range(n)]
        h2h_points = np.zeros((n, n))
        for h, aw, hg, ag in matches:
            for t, gf, ga in ((h, hg, ag), (aw, ag, hg)):
                stats[t][0] += 1
                stats[t][4] += gf
                stats[t][5] += ga
            if hg > ag:
                stats[h][1] += 1
                stats[aw][3] += 1
                stats[h][6] += pw
                h2h_points[h, aw] += pw
            elif hg < ag:
                stats[aw][1] += 1
                stats[h][3] += 1
                stats[aw][6] += pw
                h2h_points[aw, h] += pw
            else:
                stats[h][2] += 1
                stats[aw][2] += 1
                stats[h][6] += pd
                stats[aw][6] += pd
                h2h_points[h, aw] += pd
                h2h_points[aw, h] += pd

        def mini_key(group):
            """Head-to-head (points, GD, GF) inside group."""
            key = {t: [0.0, 0, 0] for t in group}
            gset = set(group)
            for h, aw, hg, ag in matches:
                if h in gset and aw in gset:
                    key[h][1] += hg - ag
                    key[aw][1] += ag - hg
                    key[h][2] += hg
                    key[aw][2] += ag
                    if hg > ag:
                        key[h][0] += pw
                    elif hg < ag:
                        key[aw][0] += pw
                    else:
                        key[h][0] += pd
                        key[aw][0] += pd
            return key

        def overall_key(t):
            s = stats[t]
            return (s[4] - s[5], s[4], s[1], -t)

        def rank_group(group, depth=0):
            """Order a points-tied group by head-to-head, then
            overall criteria."""
            if len(group) == 1:
                return list(group)
            key = mini_key(group)
            ordered = sorted(group,
                             key=lambda t: tuple(key[t]),
                             reverse=True)
            out = []
            k = 0
            while k < len(ordered):
                j = k
                while j < len(ordered) and key[ordered[j]] \
                        == key[ordered[k]]:
                    j += 1
                sub = ordered[k:j]
                if len(sub) == 1:
                    out.extend(sub)
                elif len(sub) < len(group) and depth < n:
                    out.extend(rank_group(sub, depth + 1))
                else:
                    out.extend(sorted(sub, key=overall_key,
                                      reverse=True))
                k = j
            return out

        by_points = sorted(range(n), key=lambda t: stats[t][6],
                           reverse=True)
        order = []
        k = 0
        while k < n:
            j = k
            while j < n and stats[by_points[j]][6] \
                    == stats[by_points[k]][6]:
                j += 1
            order.extend(rank_group(by_points[k:j]))
            k = j
        table = []
        for t in order:
            s = stats[t]
            table.append([t + 1, s[0], s[1], s[2], s[3], s[4],
                          s[5], s[4] - s[5], s[6]])
        fields = ["order", "headToHeadPoints", "pointsWin",
                  "pointsDraw", "matchesPlayed"]
        info = StructArray(fields, [[{
            "order": np.array([[t + 1 for t in order]], dtype=float),
            "headToHeadPoints": h2h_points,
            "pointsWin": num(pw),
            "pointsDraw": num(pd),
            "matchesPlayed": num(len(matches)),
        }]])
        return multi_out(it, [np.array(table, dtype=float), info])

    return {"leaguetable": (
        leaguetable,
        "[table, info] = leaguetable(matches, nTeams, pointsWin, "
        "pointsDraw)\n"
        "جدول لیگ با شکست تساوی به سبک یوفا: matches سطرهای "
        "[home away homeGoals awayGoals] است. رتبه‌بندی نخست با "
        "امتیاز، سپس با لیگ کوچک رودررو میان تیم‌های هم‌امتیاز "
        "(امتیاز، تفاضل گل و گل زدهٔ رودررو، بازگشتی برای "
        "زیرگروه‌های همچنان مساوی) و در پایان با تفاضل گل کلی، "
        "گل زده، شمار برد و شمارهٔ تیم است؛ پس تیمی با تفاضل گل "
        "کلی بدتر می‌تواند به سبب برد در رویارویی مستقیم بالاتر "
        "بایستد. سطرهای table به ترتیب رتبه [team played won "
        "drawn lost goalsFor goalsAgainst goalDiff points] است "
        "و info ترتیب رتبه و ماتریس امتیاز رودررو را می‌دهد. "
        "امتیاز برد و مساوی پیش‌فرض ۳ و ۱ است.\n"
        "مثال: [table, info] = leaguetable([1 2 1 0; 2 3 5 0; "
        "3 1 1 0; 1 3 2 0; 2 1 0 0; 3 2 0 1], 3)",
        (-1, 2), "ورزش و بازی")}
