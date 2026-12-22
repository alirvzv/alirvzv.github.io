"""Phase 857: pokerequity -- Texas Hold'em equity.

Cards are rows [rank suit] with rank 2..14 (11=J, 12=Q, 13=K,
14=A) and suit 1..4.  pokerequity(hole, board, nOpponents,
trials, seed) Monte-Carlo samples unknown opponent hands and
board completions under a fixed seed; board may have 0, 3, 4 or
5 rows (pass [] preflop).  pokerequity(hole, board, oppHole)
instead enumerates every board completion exactly.  Equity is
win + tie/2 share (split pots counted fractionally with several
opponents).  Hands are evaluated over all 21 five-card subsets
with full category and kicker tie-breaking.
"""
import itertools
import math


def _eval5(cards):
    """(category, tiebreak tuple) for 5 cards (rank, suit)."""
    ranks = sorted((c[0] for c in cards), reverse=True)
    flush = len({c[1] for c in cards}) == 1
    uniq = sorted(set(ranks), reverse=True)
    straight_high = None
    if len(uniq) == 5:
        if uniq[0] - uniq[4] == 4:
            straight_high = uniq[0]
        elif uniq == [14, 5, 4, 3, 2]:
            straight_high = 5
    counts = {}
    for r in ranks:
        counts[r] = counts.get(r, 0) + 1
    groups = sorted(counts.items(), key=lambda kv: (kv[1], kv[0]),
                    reverse=True)
    pattern = tuple(sorted(counts.values(), reverse=True))
    kickers = tuple(r for r, _ in groups)
    if straight_high and flush:
        return (8, (straight_high,))
    if pattern == (4, 1):
        return (7, kickers)
    if pattern == (3, 2):
        return (6, kickers)
    if flush:
        return (5, tuple(ranks))
    if straight_high:
        return (4, (straight_high,))
    if pattern == (3, 1, 1):
        return (3, kickers)
    if pattern == (2, 2, 1):
        return (2, kickers)
    if pattern == (2, 1, 1, 1):
        return (1, kickers)
    return (0, tuple(ranks))


def _eval7(cards):
    return max(_eval5(list(combo))
               for combo in itertools.combinations(cards, 5))


_CATEGORIES = ["highCard", "pair", "twoPair", "trips", "straight",
               "flush", "fullHouse", "quads", "straightFlush"]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def cards_of(v, name, allowed):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"pokerequity: {name} ماتریس کارت "
                            "است") from None
        if arr.size == 0:
            if 0 in allowed:
                return []
            raise EvalError(f"pokerequity: {name} تهی نیست")
        if arr.ndim != 2 or arr.shape[1] != 2 \
                or arr.shape[0] not in allowed:
            raise EvalError(
                f"pokerequity: {name} ماتریس کارت با سطرهای "
                "[rank suit] و شمار مجاز سطر است")
        cards = []
        for row in arr:
            r, s = float(row[0]), float(row[1])
            if r != int(r) or not 2 <= r <= 14 \
                    or s != int(s) or not 1 <= s <= 4:
                raise EvalError(
                    "pokerequity: rank میان ۲ و ۱۴ و suit میان ۱ "
                    "و ۴ است")
            cards.append((int(r), int(s)))
        return cards

    def pokerequity(it, a):
        if not 2 <= len(a) <= 5:
            raise EvalError(
                "pokerequity دو تا پنج ورودی می‌خواهد: "
                "[equity, info] = pokerequity(hole, board, "
                "nOpponents, trials, seed) یا "
                "pokerequity(hole, board, oppHole)")
        hole = cards_of(a[0], "hole", (2,))
        board = cards_of(a[1], "board", (0, 3, 4, 5))
        exact = False
        opp_hole = None
        n_opp, trials, seed = 1, 20000, 1
        if len(a) > 2:
            try:
                third = np.asarray(H["as_array"](a[2]), dtype=float)
            except Exception:
                raise EvalError("pokerequity: ورودی سوم شمار "
                                "حریفان یا کارت‌های حریف است") \
                    from None
            if third.ndim == 2 and third.shape == (2, 2):
                opp_hole = cards_of(a[2], "oppHole", (2,))
                exact = True
                if len(a) > 3:
                    raise EvalError("pokerequity: در شیوهٔ دقیق "
                                    "ورودی افزوده نیست")
            else:
                try:
                    n_opp = float(H["scalar"](a[2]))
                except Exception:
                    raise EvalError("pokerequity: nOpponents عدد "
                                    "صحیح است") from None
                if n_opp != int(n_opp) or not 1 <= n_opp <= 9:
                    raise EvalError("pokerequity: nOpponents میان "
                                    "۱ و ۹ است")
                n_opp = int(n_opp)
        if not exact:
            if len(a) > 3:
                try:
                    trials = float(H["scalar"](a[3]))
                except Exception:
                    raise EvalError("pokerequity: trials عدد صحیح "
                                    "است") from None
                if trials != int(trials) \
                        or not 100 <= trials <= 200000:
                    raise EvalError("pokerequity: trials میان ۱۰۰ "
                                    "و ۲۰۰۰۰۰ است")
                trials = int(trials)
            if len(a) > 4:
                try:
                    seed = float(H["scalar"](a[4]))
                except Exception:
                    raise EvalError("pokerequity: seed عدد صحیح "
                                    "است") from None
                if seed != int(seed) or not 0 <= seed <= 2 ** 31 - 1:
                    raise EvalError("pokerequity: seed عدد صحیح "
                                    "نامنفی است")
                seed = int(seed)
        known = hole + board + (opp_hole or [])
        if len(set(known)) != len(known):
            raise EvalError("pokerequity: کارت تکراری در ورودی "
                            "است")
        deck = [(r, s) for r in range(2, 15) for s in range(1, 5)
                if (r, s) not in set(known)]
        need_board = 5 - len(board)
        wins = ties = losses = 0.0
        equity_sum = 0.0
        category_counts = [0] * 9
        if exact:
            combos = list(itertools.combinations(deck, need_board))
            total = len(combos)
            for extra in combos:
                full = board + list(extra)
                hero = _eval7(hole + full)
                opp = _eval7(opp_hole + full)
                category_counts[hero[0]] += 1
                if hero > opp:
                    wins += 1
                    equity_sum += 1
                elif hero == opp:
                    ties += 1
                    equity_sum += 0.5
                else:
                    losses += 1
        else:
            rng = np.random.default_rng(seed)
            total = trials
            need = need_board + 2 * n_opp
            deck_arr = np.array(deck)
            for _ in range(trials):
                idx = rng.choice(len(deck), size=need,
                                 replace=False)
                drawn = [deck[k] for k in idx]
                full = board + drawn[:need_board]
                hero = _eval7(hole + full)
                category_counts[hero[0]] += 1
                best_opp = None
                n_tied = 0
                hero_best = True
                for o in range(n_opp):
                    opp_cards = drawn[need_board + 2 * o:
                                      need_board + 2 * o + 2]
                    val = _eval7(opp_cards + full)
                    if val > hero:
                        hero_best = False
                    elif val == hero:
                        n_tied += 1
                if not hero_best:
                    losses += 1
                elif n_tied:
                    ties += 1
                    equity_sum += 1.0 / (n_tied + 1)
                else:
                    wins += 1
                    equity_sum += 1
        equity = equity_sum / total
        se = math.sqrt(max(equity * (1 - equity), 0.0) / total) \
            if not exact else 0.0
        fields = ["equity", "winProb", "tieProb", "lossProb",
                  "stdErr", "trials", "exact", "heroCategoryProb"]
        info = StructArray(fields, [[{
            "equity": num(equity),
            "winProb": num(wins / total),
            "tieProb": num(ties / total),
            "lossProb": num(losses / total),
            "stdErr": num(se),
            "trials": num(total),
            "exact": num(1 if exact else 0),
            "heroCategoryProb": np.array(
                [[c / total for c in category_counts]], dtype=float),
        }]])
        return multi_out(it, [num(equity), info])

    return {"pokerequity": (
        pokerequity,
        "[equity, info] = pokerequity(hole, board, nOpponents, "
        "trials, seed)  یا  [equity, info] = pokerequity(hole, "
        "board, oppHole)\n"
        "برابری دست در تگزاس هولدم: کارت‌ها سطرهای [rank suit] "
        "هستند با rank میان ۲ تا ۱۴ (۱۱ سرباز، ۱۲ بی‌بی، ۱۳ شاه، "
        "۱۴ آس) و suit میان ۱ تا ۴؛ board صفر، سه، چهار یا پنج "
        "سطر دارد (پیش‌فلاپ [] بدهید). با شمار حریفان، دست‌های "
        "حریف و تکمیل board با بذر ثابت مونت‌کارلو نمونه‌برداری "
        "می‌شود؛ با کارت‌های حریف oppHole همهٔ تکمیل‌های board "
        "دقیقاً شمرده می‌شوند. equity سهم برد به‌علاوهٔ سهم "
        "مساوی است و info احتمال برد/مساوی/باخت، خطای معیار و "
        "توزیع دستهٔ دست نهایی قهرمان را می‌دهد؛ ارزیابی دست با "
        "هر ۲۱ زیرمجموعهٔ پنج‌کارتی و شکست تساوی کامل کیکر است.\n"
        "مثال: [equity, info] = pokerequity([14 1; 14 2], [], 1, "
        "20000, 7)",
        (-1, 2), "ورزش و بازی")}
