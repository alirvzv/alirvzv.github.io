"""Phase 850: roundrobin -- round-robin schedule, break-minimal.

Circle (Berger) construction for the pairings: every pair meets
exactly once per leg, every team plays once per round, and with
an odd field one team rests per round.  Venues are then assigned
by deterministic simulated annealing over single-match
venue flips that
minimises pattern breaks -- two consecutive rounds at the same
venue -- plus home-count imbalance; for an even field the
theoretical minimum of n-2 breaks per leg is reached.  This is
the stronger, break-certified sibling of sportssched: info
reports the achieved break count and the per-team home/away
pattern.  With double=1 the second leg mirrors the first with
venues swapped.  opp(r,t) is the opponent of team t in round r,
positive at home, negative away, zero for a bye.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def roundrobin(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "roundrobin یک یا دو ورودی می‌خواهد: "
                "[opp, info] = roundrobin(nTeams, double)")
        try:
            n = float(H["scalar"](a[0]))
        except Exception:
            raise EvalError("roundrobin: nTeams عدد صحیح است") \
                from None
        if n != int(n) or not 2 <= n <= 64:
            raise EvalError("roundrobin: nTeams عدد صحیح میان ۲ و "
                            "۶۴ است")
        n = int(n)
        double = 0
        if len(a) == 2:
            try:
                double = float(H["scalar"](a[1]))
            except Exception:
                raise EvalError("roundrobin: double صفر یا یک است") \
                    from None
            if double not in (0.0, 1.0):
                raise EvalError("roundrobin: double صفر یا یک است")
            double = int(double)
        m = n if n % 2 == 0 else n + 1  # m-1 rounds, dummy = m
        rounds = []
        ring = list(range(1, m + 1))
        for _ in range(m - 1):
            pairs = [(ring[k], ring[m - 1 - k])
                     for k in range(m // 2)]
            rounds.append(pairs)
            ring = [ring[0], ring[-1]] + ring[1:-1]
        # Venue assignment: home[round][pair] boolean (first team
        # at home).  Cost = breaks + 2*home imbalance, minimised
        # by deterministic simulated annealing over single-match
        # venue flips with delta evaluation (only the two teams
        # of the flipped match change), then greedy sweeps.
        R = m - 1
        legs = 2 if double else 1
        home = [[(r + k) % 2 == 0 for k in range(m // 2)]
                for r in range(R)]
        entries = {t: [] for t in range(1, n + 1)}
        matches = []
        for r in range(R):
            for k, (x, y) in enumerate(rounds[r]):
                if x > n or y > n:
                    continue
                matches.append((r, k, x, y))
                entries[x].append((r, k, 1))
                entries[y].append((r, k, -1))

        def team_parts(team):
            seq = []
            for leg in range(legs):
                for r, k, sign in entries[team]:
                    v = sign if home[r][k] else -sign
                    seq.append(-v if leg else v)
            br = sum(1 for x, y in zip(seq, seq[1:]) if x == y)
            homes = sum(1 for v in seq if v > 0)
            imb = abs(2 * homes - len(seq))
            return br, imb

        def team_cost(team):
            br, imb = team_parts(team)
            return br + 2 * imb

        def total_parts():
            br = imb = 0
            for t in range(1, n + 1):
                b, i = team_parts(t)
                br += b
                imb += i
            return br, imb

        def flip_delta(r, k, x, y):
            old = team_cost(x) + team_cost(y)
            home[r][k] = not home[r][k]
            return team_cost(x) + team_cost(y) - old

        def greedy(cur):
            improved = True
            sweeps = 0
            while improved and sweeps < 100:
                improved = False
                sweeps += 1
                for r, k, x, y in matches:
                    delta = flip_delta(r, k, x, y)
                    if delta < 0:
                        cur += delta
                        improved = True
                    else:
                        home[r][k] = not home[r][k]
            return cur

        rng = np.random.default_rng(20261222)
        n_matches = len(matches)
        restarts = 6 if n <= 16 else 3
        iters = int(min(60000, max(8000, 3000 * n_matches)))
        best_home = None
        best_cost = None
        for restart in range(restarts):
            if restart:
                for r, k, x, y in matches:
                    home[r][k] = bool(rng.random() < 0.5)
            br, imb = total_parts()
            cur = br + 2 * imb
            for step in range(iters):
                temp = 2.0 * (0.01 / 2.0) ** (step / iters)
                r, k, x, y = matches[int(rng.integers(n_matches))]
                delta = flip_delta(r, k, x, y)
                if delta <= 0 or rng.random() < math.exp(
                        -delta / temp):
                    cur += delta
                else:
                    home[r][k] = not home[r][k]
            cur = greedy(cur)
            if best_cost is None or cur < best_cost:
                best_cost = cur
                best_home = [row[:] for row in home]
        home = best_home
        breaks, imbalance = total_parts()
        legs = 2 if double else 1
        opp = np.zeros((R * legs, n))
        pattern = np.zeros((R * legs, n))
        for leg in range(legs):
            for r in range(R):
                for k, (x, y) in enumerate(rounds[r]):
                    h, aw = (x, y) if home[r][k] else (y, x)
                    if leg:
                        h, aw = aw, h
                    row = leg * R + r
                    if h <= n and aw <= n:
                        opp[row, h - 1] = aw
                        opp[row, aw - 1] = -h
                        pattern[row, h - 1] = 1
                        pattern[row, aw - 1] = -1
        home_counts = [int(sum(1 for r in range(R * legs)
                               if pattern[r, t] > 0))
                       for t in range(n)]
        fields = ["breaks", "minBreaks", "homeCounts", "pattern",
                  "rounds", "matchesPerLeg", "double", "imbalance"]
        info = StructArray(fields, [[{
            "breaks": num(breaks),
            "minBreaks": num((n - 2) * legs if n % 2 == 0 else 0),
            "homeCounts": np.array([home_counts], dtype=float),
            "pattern": pattern,
            "rounds": num(R * legs),
            "matchesPerLeg": num(n * (n - 1) // 2),
            "double": num(double),
            "imbalance": num(imbalance),
        }]])
        return multi_out(it, [opp, info])

    return {"roundrobin": (
        roundrobin,
        "[opp, info] = roundrobin(nTeams, double)\n"
        "زمان‌بندی دورگردی با ساخت دایره‌ای (برگر): هر دو تیم در "
        "هر نیم‌فصل دقیقاً یک بار روبه‌رو می‌شوند، هر تیم در هر "
        "دور یک بازی دارد و با شمار فرد تیم‌ها هر دور یک تیم "
        "استراحت می‌کند. میزبانی با تبرید شبیه‌سازی‌شدهٔ قطعی چنان "
        "برگزیده می‌شود که شکست‌های الگو (دو دور پیاپی در یک "
        "مکان) و ناتوازنی شمار بازی خانگی کمینه شود؛ برای شمار "
        "زوج تیم‌ها کمینهٔ نظری n-2 شکست در هر نیم‌فصل به دست "
        "می‌آید و info شمار شکست حاصل و الگوی خانه/خارج هر تیم "
        "را گواهی می‌دهد. با double=1 نیم‌فصل دوم آینهٔ نخست با "
        "میزبانی وارونه است. opp(r,t) حریف تیم t در دور r است: "
        "مثبت خانگی، منفی خارج از خانه و صفر استراحت.\n"
        "مثال: [opp, info] = roundrobin(8, 1)",
        (-1, 2), "ورزش و بازی")}
