"""Phase 864: voting rules side by side (voting).

ballots is voters x candidates; each row is one voter's ranking
(most preferred first).  Borda (points c-1..0), plurality, IRV
(instant runoff; lowest count eliminated, ties eliminate the
highest index) and the Condorcet pairwise matrix with Copeland
scores are all computed from the same ballots, because the rules
regularly disagree.  The headline winner is the Condorcet winner
when one exists, else the Borda winner; ties go to the lowest
index.  irvRounds holds first-choice counts per round with -1
for already-eliminated candidates.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def voting(it, a):
        if len(a) != 1:
            raise EvalError(
                "voting یک ورودی می‌خواهد: [winner, info] = voting(ballots)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("voting: ballots ماتریس عددی است، نه رشته")
        arr = H["as_array"](a[0])
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError("voting: ballots مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.size == 0:
            raise EvalError("voting: ballots ماتریس ناتهی است")
        voters, cands = arr.shape
        if voters > 100000 or cands > 200:
            raise EvalError("voting: انتخابات بیش از اندازه بزرگ است")
        if cands < 2:
            raise EvalError("voting: دست‌کم دو نامزد لازم است")
        ballots = []
        for row in arr:
            if (not np.all(np.isfinite(row))
                    or sorted(int(x) for x in row)
                    != list(range(1, cands + 1))):
                raise EvalError(
                    "voting: هر سطر ballots جایگشتی از ۱ تا شمار "
                    "نامزدهاست (رتبه‌بندی کامل)")
            ballots.append([int(x) - 1 for x in row])
        # Rank of each candidate on each ballot.
        rank = [[0] * cands for _ in range(voters)]
        for i, row in enumerate(ballots):
            for pos, c in enumerate(row):
                rank[i][c] = pos
        borda = [sum(cands - 1 - rank[i][c] for i in range(voters))
                 for c in range(cands)]
        plurality = [sum(1 for row in ballots if row[0] == c)
                     for c in range(cands)]
        pairwise = [[0] * cands for _ in range(cands)]
        for x in range(cands):
            for y in range(cands):
                if x != y:
                    pairwise[x][y] = sum(
                        1 for i in range(voters)
                        if rank[i][x] < rank[i][y])
        condorcet = 0
        for x in range(cands):
            if all(pairwise[x][y] > pairwise[y][x]
                   for y in range(cands) if y != x):
                condorcet = x + 1
                break
        copeland = []
        for x in range(cands):
            score = 0.0
            for y in range(cands):
                if x == y:
                    continue
                if pairwise[x][y] > pairwise[y][x]:
                    score += 1.0
                elif pairwise[x][y] == pairwise[y][x]:
                    score += 0.5
            copeland.append(score)
        # IRV.
        alive = [True] * cands
        rounds = []
        irv_winner = None
        for _ in range(cands):
            counts = [0] * cands
            for row in ballots:
                for c in row:
                    if alive[c]:
                        counts[c] += 1
                        break
            rounds.append([counts[c] if alive[c] else -1
                           for c in range(cands)])
            remaining = [c for c in range(cands) if alive[c]]
            if len(remaining) == 1:
                irv_winner = remaining[0]
                break
            low = min(counts[c] for c in remaining)
            # Eliminate the highest index among the lowest.
            out = max(c for c in remaining if counts[c] == low)
            alive[out] = False
        if irv_winner is None:
            raise EvalError("voting: شمارش IRV به سرانجام نرسید")
        borda_winner = int(np.argmax(borda)) + 1
        winner = condorcet if condorcet else borda_winner
        fields = ["bordaScores", "bordaWinner", "pluralityScores",
                  "pluralityWinner", "irvWinner", "irvRounds",
                  "condorcetWinner", "pairwise", "copelandScores",
                  "copelandWinner", "nVoters", "nCandidates"]
        row = {
            "bordaScores": np.array([borda], dtype=float),
            "bordaWinner": num(borda_winner),
            "pluralityScores": np.array([plurality], dtype=float),
            "pluralityWinner": num(int(np.argmax(plurality)) + 1),
            "irvWinner": num(irv_winner + 1),
            "irvRounds": np.array(rounds, dtype=float),
            "condorcetWinner": num(condorcet),
            "pairwise": np.array(pairwise, dtype=float),
            "copelandScores": np.array([copeland]),
            "copelandWinner": num(int(np.argmax(copeland)) + 1),
            "nVoters": num(voters),
            "nCandidates": num(cands),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(winner), info])

    return {
        "voting": (
            voting,
            "[winner, info] = voting(ballots)\n"
            "روش‌های رأی‌گیری کنار هم: هر سطر ballots رتبه‌بندی یک "
            "رأی‌دهنده از نامزدهاست (محبوب‌ترین نخست). امتیاز بوردا "
            "(c-1 تا ۰)، رأی نخست، حذف تدریجی IRV (کم‌رأی‌ترین حذف "
            "می‌شود و در تساوی نمایهٔ بزرگ‌تر)، ماتریس دوبه‌دو و "
            "امتیاز کوپلند از همان برگه‌ها حساب می‌شوند، چون روش‌ها "
            "اغلب ناسازگارند. winner برندهٔ کندورسه است اگر باشد و "
            "گرنه برندهٔ بوردا؛ condorcetWinner صفر یعنی برندهٔ "
            "کندورسه نیست (چرخه). irvRounds شمار رأی نخست هر دور "
            "است و ‎-1 یعنی نامزد پیش‌تر حذف شده است.\n"
            "مثال: [winner, info] = voting([1 2 3; 1 2 3; 1 2 3; "
            "2 3 1; 2 3 1])",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
