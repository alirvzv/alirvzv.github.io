"""Phase 484: sports league scheduling (sportssched).

sportssched(nTeams, double): single (or mirrored double) round
robin for nTeams teams -- every pair meets once per half, one match
per team per round, a bye each round when nTeams is odd.  Fixtures
come from the circle method; home/away orientation is then chosen
exactly (binary program, HiGHS via scipy.optimize.milp) to minimise
the total number of breaks (a team playing two consecutive rounds at
the same venue), subject to balanced home counts.  In the mirrored
double round robin the second half repeats the first half's fixtures
with venues swapped.

Output opp(r,t) is team t's opponent in round r, positive at home,
negative away, 0 for a bye.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def sportssched(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError("sportssched یک یا دو ورودی می‌خواهد: "
                            "[opp, info] = sportssched(nTeams, "
                            "double)")
        try:
            nv = np.asarray(H["as_array"](a[0]), dtype=float)
        except Exception:
            raise EvalError("sportssched: nTeams باید عددی باشد") \
                from None
        if nv.size != 1 or nv.ravel()[0] < 2 \
                or nv.ravel()[0] != int(nv.ravel()[0]) \
                or nv.ravel()[0] > 30:
            raise EvalError("sportssched: nTeams عدد صحیح میان 2 و "
                            "30 است")
        n = int(nv.ravel()[0])
        double = False
        if len(a) == 2:
            try:
                dv = np.asarray(H["as_array"](a[1]), dtype=float)
            except Exception:
                raise EvalError("sportssched: double باید عددی باشد") \
                    from None
            if dv.size != 1 or dv.ravel()[0] not in (0.0, 1.0):
                raise EvalError("sportssched: double صفر یا یک است")
            double = bool(dv.ravel()[0])

        m = n if n % 2 == 0 else n + 1  # dummy team n = bye
        rounds_half = m - 1
        # Circle method fixtures: list per round of (i, j) pairs.
        fixtures = []
        ring = list(range(m))
        for r in range(rounds_half):
            pairs = []
            for k in range(m // 2):
                pairs.append((ring[k], ring[m - 1 - k]))
            fixtures.append(pairs)
            ring = [ring[0]] + [ring[-1]] + ring[1:-1]
        matches = [(r, i, j) for r in range(rounds_half)
                   for (i, j) in fixtures[r] if i < n and j < n]
        midx = {mt: k for k, mt in enumerate(matches)}
        R = rounds_half * (2 if double else 1)

        # Venue expression per team/round: home = coef * x + const,
        # where x is the match orientation variable (1 = first-named
        # team at home in the first half).
        venue = {}  # (t, r) -> (var, coef, const)
        for r in range(rounds_half):
            for (i, j) in fixtures[r]:
                if i >= n or j >= n:
                    continue
                v = midx[(r, i, j)]
                venue[(i, r)] = (v, 1.0, 0.0)
                venue[(j, r)] = (v, -1.0, 1.0)
                if double:
                    r2 = r + rounds_half
                    venue[(i, r2)] = (v, -1.0, 1.0)
                    venue[(j, r2)] = (v, 1.0, 0.0)
        # Break variables between consecutive played rounds.
        break_defs = []
        for t in range(n):
            played = [r for r in range(R) if (t, r) in venue]
            for r1, r2 in zip(played, played[1:]):
                break_defs.append((t, r1, r2))
        nvar = len(matches) + len(break_defs)
        rows, cols, vals, lb, ub = [], [], [], [], []

        def add(terms, lo, hi):
            r = len(lb)
            for c, v in terms:
                rows.append(r)
                cols.append(c)
                vals.append(v)
            lb.append(lo)
            ub.append(hi)

        for bi, (t, r1, r2) in enumerate(break_defs):
            b = len(matches) + bi
            v1, c1, k1 = venue[(t, r1)]
            v2, c2, k2 = venue[(t, r2)]
            # Break = same venue: b >= h1 + h2 - 1 (both home) and
            # b >= 1 - h1 - h2 (both away).
            add([(b, 1.0), (v1, -c1), (v2, -c2)],
                k1 + k2 - 1, np.inf)
            add([(b, 1.0), (v1, c1), (v2, c2)],
                1 - k1 - k2, np.inf)
        if not double:
            games = n - 1 if n % 2 == 0 else n - 1
            lo_h, hi_h = games // 2, games - games // 2
            for t in range(n):
                terms = []
                const = 0.0
                for r in range(R):
                    if (t, r) in venue:
                        v, coef, k = venue[(t, r)]
                        terms.append((v, coef))
                        const += k
                add(terms, lo_h - const, hi_h - const)
        cvec = np.zeros(nvar)
        cvec[len(matches):] = 1.0

        from scipy.optimize import milp, LinearConstraint, Bounds
        from scipy import sparse
        A = sparse.coo_matrix((vals, (rows, cols)),
                              shape=(len(lb), nvar)).tocsc()
        res = milp(cvec, integrality=np.ones(nvar),
                   bounds=Bounds(np.zeros(nvar), np.ones(nvar)),
                   constraints=LinearConstraint(
                       A, np.array(lb, dtype=float),
                       np.array(ub, dtype=float)),
                   options={"time_limit": 60, "mip_rel_gap": 0.0})
        if res.x is None:
            raise EvalError("sportssched: جهت‌دهی میزبانی شدنی یافت "
                            "نشد")
        x = np.round(res.x)
        opp = np.zeros((R, n))
        home_counts = np.zeros(n)
        breaks = 0
        for t in range(n):
            played = []
            for r in range(R):
                if (t, r) not in venue:
                    continue
                v, coef, k = venue[(t, r)]
                home = coef * x[v] + k > 0.5
                # Opponent from fixtures.
                rr = r % rounds_half
                opponent = next(j if i == t else i
                                for (i, j) in fixtures[rr]
                                if t in (i, j))
                opp[r, t] = (opponent + 1) if home \
                    else -(opponent + 1)
                home_counts[t] += 1 if home else 0
                played.append(home)
            breaks += sum(1 for h1, h2 in zip(played, played[1:])
                          if h1 == h2)
        fields = ["breaks", "homeCounts", "rounds", "optimal"]
        row = {
            "breaks": num(breaks),
            "homeCounts": home_counts.reshape(1, -1),
            "rounds": num(R),
            "optimal": H["logical_scalar"](bool(res.status == 0)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [opp, info])

    return {"sportssched": (
        sportssched,
        "[opp, info] = sportssched(nTeams, double)\n"
        "برنامهٔ لیگ دور رفت (و با double=1 رفت‌وبرگشت آینه‌ای): هر دو "
        "تیم در هر نیم‌فصل یک بار روبه‌رو می‌شوند، هر تیم در هر دور یک "
        "بازی دارد و با شمار فرد تیم‌ها هر دور یک تیم استراحت می‌کند. "
        "بازی‌ها با روش دایره‌ای ساخته و جهت میزبانی چنان برگزیده "
        "می‌شود که مجموع شکست‌های الگو (دو دور پیاپی در یک مکان) با "
        "توازن شمار بازی‌های خانگی کمینه شود. opp(r,t) حریف تیم t در "
        "دور r است: مثبت خانگی، منفی خارج از خانه و صفر استراحت.\n"
        "مثال: [opp, info] = sportssched(6)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
