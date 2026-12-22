"""Phase 863: Gale-Shapley stable matching (stablematching).

Preference matrices hold order lists: row i of propPrefs is
proposer i's ranking of receivers (most preferred first), row j
of recvPrefs is receiver j's ranking of proposers.  Rectangular
markets are allowed; the short side may leave agents unmatched
(0 in the output).  Proposer-proposing gives the proposer-optimal
stable matching; 'receiver' swaps the proposing side and gives
the receiver-optimal one.  info counts proposals and verifies
stability by counting blocking pairs from scratch.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def prefs(value, name, other):
        if H["text_of"](value) is not None:
            raise EvalError(f"stablematching: {name} ماتریس عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"stablematching: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.size == 0 or arr.shape[1] != other:
            raise EvalError(
                f"stablematching: {name} باید {other} ستون داشته باشد "
                "(رتبه‌بندی کامل طرف مقابل)")
        if arr.shape[0] > 2000 or other > 2000:
            raise EvalError("stablematching: بازار بیش از اندازه بزرگ است")
        out = []
        for row in arr:
            if (not np.all(np.isfinite(row))
                    or sorted(int(x) for x in row)
                    != list(range(1, other + 1))):
                raise EvalError(
                    f"stablematching: هر سطر {name} جایگشتی از "
                    f"۱ تا {other} است")
            out.append([int(x) - 1 for x in row])
        return out

    def gale_shapley(prop_prefs, recv_rank):
        """Return (match_of_proposer, proposals); -1 = unmatched."""
        m = len(prop_prefs)
        n = len(recv_rank)
        next_choice = [0] * m
        held_by = [-1] * n          # receiver -> proposer held
        match = [-1] * m
        free = list(range(m))
        proposals = 0
        cap = m * n + m
        while free:
            p = free.pop()
            if next_choice[p] >= n:
                continue            # exhausted list: stays unmatched
            r = prop_prefs[p][next_choice[p]]
            next_choice[p] += 1
            proposals += 1
            if proposals > cap:
                raise EvalError("stablematching: سقف پیشنهادها گذشت")
            current = held_by[r]
            if current == -1:
                held_by[r] = p
                match[p] = r
            elif recv_rank[r][p] < recv_rank[r][current]:
                held_by[r] = p
                match[p] = r
                match[current] = -1
                free.append(current)
            else:
                free.append(p)
        return match, proposals

    def stablematching(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "stablematching دو یا سه ورودی می‌خواهد: "
                "[match, info] = stablematching(propPrefs, recvPrefs) "
                "یا با گزینهٔ 'receiver'")
        # Sizes first: propPrefs is m x n, recvPrefs is n x m.
        raw = []
        for v in a[:2]:
            if H["text_of"](v) is not None:
                raise EvalError(
                    "stablematching: ماتریس ترجیح عددی است، نه رشته")
            arr = np.asarray(H["as_array"](v))
            if arr.ndim != 2 or arr.size == 0:
                raise EvalError(
                    "stablematching: ماتریس ترجیح ناتهی است")
            raw.append(arr.shape)
        m, n = raw[0]
        if raw[1] != (n, m):
            raise EvalError(
                "stablematching: اگر propPrefs اندازهٔ m×n است، "
                "recvPrefs باید n×m باشد")
        prop_prefs = prefs(a[0], "propPrefs", n)
        recv_prefs = prefs(a[1], "recvPrefs", m)
        receiver_proposes = False
        if len(a) == 3:
            t = H["text_of"](a[2])
            if t is None or t.strip().lower() not in (
                    "proposer", "receiver"):
                raise EvalError(
                    "stablematching: گزینهٔ سوم 'proposer' یا "
                    "'receiver' است")
            receiver_proposes = t.strip().lower() == "receiver"
        prop_rank = [[0] * n for _ in range(m)]
        for i, row in enumerate(prop_prefs):
            for rank, r in enumerate(row):
                prop_rank[i][r] = rank
        recv_rank = [[0] * m for _ in range(n)]
        for j, row in enumerate(recv_prefs):
            for rank, p in enumerate(row):
                recv_rank[j][p] = rank
        if receiver_proposes:
            recv_match, proposals = gale_shapley(recv_prefs, prop_rank)
            match = [-1] * m
            for r, p in enumerate(recv_match):
                if p >= 0:
                    match[p] = r
        else:
            match, proposals = gale_shapley(prop_prefs, recv_rank)
        partner_of_recv = [-1] * n
        for p, r in enumerate(match):
            if r >= 0:
                partner_of_recv[r] = p
        # Independent stability audit: count blocking pairs.
        blocking = 0
        for p in range(m):
            for r in range(n):
                if match[p] == r:
                    continue
                p_wants = (match[p] == -1
                           or prop_rank[p][r] < prop_rank[p][match[p]])
                q = partner_of_recv[r]
                r_wants = (q == -1
                           or recv_rank[r][p] < recv_rank[r][q])
                if p_wants and r_wants:
                    blocking += 1
        fields = ["proposals", "blockingPairs", "matched",
                  "receiverMatch", "proposerRank", "receiverRank",
                  "proposingSide"]
        row = {
            "proposals": num(proposals),
            "blockingPairs": num(blocking),
            "matched": num(sum(1 for r in match if r >= 0)),
            "receiverMatch": np.array(
                [[q + 1 for q in partner_of_recv]], dtype=float),
            "proposerRank": np.array(
                [[prop_rank[p][r] + 1 if r >= 0 else 0
                  for p, r in enumerate(match)]], dtype=float),
            "receiverRank": np.array(
                [[recv_rank[r][q] + 1 if q >= 0 else 0
                  for r, q in enumerate(partner_of_recv)]],
                dtype=float),
            "proposingSide": ("receiver" if receiver_proposes
                              else "proposer"),
        }
        info = StructArray(fields, [[row]])
        out = np.array([[r + 1 for r in match]], dtype=float)
        return multi_out(it, [out, info])

    return {
        "stablematching": (
            stablematching,
            "[match, info] = stablematching(propPrefs, recvPrefs, "
            "'receiver')\n"
            "تطبیق پایدار گیل–شپلی: سطر i ماتریس propPrefs رتبه‌بندی "
            "پیشنهاددهندهٔ i از گیرنده‌ها و سطر j ماتریس recvPrefs "
            "رتبه‌بندی گیرندهٔ j از پیشنهاددهنده‌هاست (محبوب‌ترین "
            "نخست). match گیرندهٔ هر پیشنهاددهنده است و صفر یعنی "
            "بی‌جفت؛ بازار مستطیلی هم پذیرفته است. پیشنهاد از سوی "
            "پیشنهاددهنده‌ها تطبیق بهینه برای آنان و گزینهٔ "
            "'receiver' تطبیق بهینه برای گیرنده‌ها را می‌دهد. info "
            "شمار پیشنهادها، شمار جفت‌های مسدودکننده (باید صفر باشد)، "
            "جفت هر گیرنده و رتبهٔ جفت هر کس را می‌دهد.\n"
            "مثال: [match, info] = stablematching([1 2 3; 1 3 2; "
            "2 1 3], [2 1 3; 1 3 2; 1 2 3])",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
