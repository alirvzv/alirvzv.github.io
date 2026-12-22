"""Phase 822: TSP local search with 2-opt, Or-opt and full
3-opt.  tsp2opt already exists (2-opt only, from coordinates);
this stronger variant works on a symmetric distance matrix,
starts from nearest-neighbour multi-start (or a given tour), and
cycles 2-opt, Or-opt segment relocation (lengths 1..3, both
orientations) and 3-opt segment reconnection until no move in
any neighbourhood improves the closed tour.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def tsp3opt(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "tsp3opt یک یا دو ورودی می‌خواهد: "
                "[tour, len, info] = tsp3opt(D [, tour0])")
        try:
            dist = np.asarray(H["as_array"](a[0]), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError("tsp3opt: D باید عددی باشد") from None
        if dist.ndim != 2 or dist.shape[0] != dist.shape[1] \
                or dist.shape[0] < 3:
            raise EvalError(
                "tsp3opt: D ماتریس مربعی فاصلهٔ دست‌کم ۳ شهر است")
        if not np.all(np.isfinite(dist)):
            raise EvalError("tsp3opt: D مقدار نامتناهی دارد")
        if np.any(dist < 0) or np.any(np.abs(np.diag(dist)) > 1e-12):
            raise EvalError(
                "tsp3opt: فاصله نامنفی و قطر D صفر است")
        if np.max(np.abs(dist - dist.T)) > 1e-9 * max(
                1.0, float(np.max(dist))):
            raise EvalError(
                "tsp3opt: D باید متقارن باشد؛ 2-opt و 3-opt "
                "برای فاصلهٔ نامتقارن معتبر نیستند")
        n = dist.shape[0]
        if n > 120:
            raise EvalError("tsp3opt: حداکثر ۱۲۰ شهر پشتیبانی می‌شود")
        d = dist.tolist()

        def tour_len(tour):
            return float(sum(d[tour[i]][tour[(i + 1) % n]]
                             for i in range(n)))

        if len(a) == 2:
            try:
                t0 = np.asarray(H["as_array"](a[1]),
                                dtype=float).ravel()
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    "tsp3opt: tour0 جایگشت شهرهاست") from None
            if t0.size != n or sorted(t0.tolist()) != \
                    [float(i + 1) for i in range(n)]:
                raise EvalError(
                    f"tsp3opt: tour0 جایگشتی از ۱ تا {n} است")
            tour = [int(v) - 1 for v in t0]
        else:
            best_nn = None
            for start in range(n):
                unvisited = set(range(n))
                unvisited.remove(start)
                cand = [start]
                while unvisited:
                    nxt = min(unvisited,
                              key=lambda c: (d[cand[-1]][c], c))
                    cand.append(nxt)
                    unvisited.remove(nxt)
                length = tour_len(cand)
                if best_nn is None or length < best_nn[0] - 1e-12:
                    best_nn = (length, cand)
            tour = best_nn[1]
        initial = tour_len(tour)
        moves = {"two": 0, "or": 0, "three": 0}
        rounds = 0
        improved = True
        while improved and rounds < 1000:
            improved = False
            rounds += 1
            # ---- 2-opt, first improvement
            done = False
            for i in range(n - 1):
                if done:
                    break
                for j in range(i + 1, n):
                    if i == 0 and j == n - 1:
                        continue
                    a1, a2 = tour[i], tour[(i + 1) % n]
                    b1, b2 = tour[j], tour[(j + 1) % n]
                    delta = (d[a1][b1] + d[a2][b2]
                             - d[a1][a2] - d[b1][b2])
                    if delta < -1e-12:
                        tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])
                        moves["two"] += 1
                        improved = done = True
                        break
            if improved:
                continue
            # ---- Or-opt: relocate segments of length 1..3
            for seg_len in (1, 2, 3):
                if done or seg_len >= n:
                    continue
                for start in range(n):
                    if done:
                        break
                    seg = [tour[(start + t) % n]
                           for t in range(seg_len)]
                    rest = [tour[(start + seg_len + t) % n]
                            for t in range(n - seg_len)]
                    prev0 = tour[start - 1]
                    next0 = tour[(start + seg_len) % n]
                    removal = (-d[prev0][seg[0]]
                               - d[seg[-1]][next0]
                               + d[prev0][next0])
                    for orient in (seg, seg[::-1]):
                        if done:
                            break
                        if seg_len == 1 and orient is not seg:
                            continue
                        for pos in range(len(rest)):
                            prev_c = rest[pos - 1]
                            next_c = rest[pos]
                            delta = (removal + d[prev_c][orient[0]]
                                     + d[orient[-1]][next_c]
                                     - d[prev_c][next_c])
                            if delta < -1e-12:
                                tour = (rest[:pos] + orient
                                        + rest[pos:])
                                moves["or"] += 1
                                improved = done = True
                                break
            if improved:
                continue
            # ---- 3-opt: reconnect three segments, all ways
            for i in range(n):
                if done:
                    break
                for j in range(i + 1, n):
                    if done:
                        break
                    for k in range(j + 1, n):
                        seg_a = tour[i + 1:j + 1]
                        seg_b = tour[j + 1:k + 1]
                        seg_c = tour[k + 1:] + tour[:i + 1]
                        if not seg_a or not seg_b or not seg_c:
                            continue
                        removed = (d[seg_c[-1]][seg_a[0]]
                                   + d[seg_a[-1]][seg_b[0]]
                                   + d[seg_b[-1]][seg_c[0]])
                        options = []
                        for order in ((seg_b, seg_c),
                                      (seg_c, seg_b)):
                            for flip1 in (False, True):
                                for flip2 in (False, True):
                                    s1 = order[0][::-1] if flip1 \
                                        else order[0]
                                    s2 = order[1][::-1] if flip2 \
                                        else order[1]
                                    added = (d[seg_a[-1]][s1[0]]
                                             + d[s1[-1]][s2[0]]
                                             + d[s2[-1]][seg_a[0]])
                                    options.append(
                                        (added - removed, s1, s2))
                        delta, s1, s2 = min(
                            options, key=lambda o: o[0])
                        if delta < -1e-12:
                            tour = seg_a + s1 + s2
                            moves["three"] += 1
                            improved = done = True
                            break
        # Rotate so the tour starts at city 1.
        cut = tour.index(0)
        tour = tour[cut:] + tour[:cut]
        length = tour_len(tour)
        fields = ["initialLength", "moves2opt", "movesOropt",
                  "moves3opt", "rounds"]
        row = {
            "initialLength": np.array([[initial]]),
            "moves2opt": np.array([[float(moves["two"])]]),
            "movesOropt": np.array([[float(moves["or"])]]),
            "moves3opt": np.array([[float(moves["three"])]]),
            "rounds": np.array([[float(rounds)]]),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](
            it, [np.array([[float(c + 1) for c in tour]]),
                 np.array([[length]]), info])

    help_text = (
        "[tour, len, info] = tsp3opt(D [, tour0])\n"
        "بهبود محلی مسیر فروشندهٔ دوره‌گرد با سه همسایگی: D "
        "ماتریس فاصلهٔ متقارن شهرهاست و tour0 مسیر آغازین "
        "اختیاری (جایگشت ۱ تا n)؛ بی آن، نزدیک‌ترین همسایه از "
        "هر شهر شروع می‌شود و بهترین می‌ماند. سپس چرخه‌ای از "
        "2-opt، جابه‌جایی قطعه‌های ۱ تا ۳تایی Or-opt در هر دو "
        "جهت، و اتصال دوبارهٔ سه قطعهٔ 3-opt تا جایی ادامه "
        "می‌یابد که هیچ حرکتی در هیچ همسایگی تور بسته را "
        "کوتاه‌تر نکند. tour جایگشتی آغازشده از شهر ۱، len طول "
        "تور بسته و info طول آغازین و شمار حرکت‌های هر همسایگی "
        "را می‌دهد. حداکثر ۱۲۰ شهر؛ فاصلهٔ نامتقارن خطاست.\n"
        "مثال: [tour, len, info] = tsp3opt("
        "[0 1 1.41 1; 1 0 1 1.41; 1.41 1 0 1; 1 1.41 1 0], "
        "[1 3 2 4])")
    return {"tsp3opt": (tsp3opt, help_text, (-1, 3),
                        "جعبه‌ابزار مهندسی صنایع")}
