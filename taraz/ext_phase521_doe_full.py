"""Phase 521: full and fractional factorial design generation.

doe_full(k) is the 2^k full factorial in standard (Yates) order.
'Fraction', p builds the regular 2^(k-p) fraction whose generators
maximize resolution, then minimize aberration (fewest shortest
defining words), found by exhaustive search over generator subsets
when the combinatorics allow and by greedy completion otherwise.
The defining-contrast subgroup, resolution, generator strings and
the alias groups of main effects and two-factor interactions are
reported; 'Center' adds center points, 'Replicates' repeats the
design, 'Seed' shuffles run order deterministically (the standard
order column is kept in info).
"""
import itertools
import math

import numpy as np


def _letters(idx):
    return "".join(chr(ord("A") + i) for i in idx)


def _word_name(word):
    return "I" if not word else _letters(sorted(word))


def register(H):
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def doe_full(it, a):
        if len(a) < 1:
            raise EvalError(
                "doe_full ورودی می‌خواهد: [X, info] = doe_full(4, "
                "'Fraction', 1)")
        try:
            k = float(H["scalar"](a[0]))
        except EvalError:
            raise EvalError("doe_full: k شمار عامل‌هاست") from None
        if k != int(k) or not 2 <= k <= 12:
            raise EvalError("doe_full: k صحیح میان 2 و 12 است")
        k = int(k)
        opts = H["name_value"](
            "doe_full", a[1:],
            ["Fraction", "Center", "Replicates", "Seed"])
        def opt(name, default):
            if name not in opts:
                return default
            try:
                return float(H["scalar"](opts[name]))
            except EvalError:
                raise EvalError(
                    f"doe_full: گزینهٔ {name} اسکالر است") from None
        p = opt("Fraction", 0)
        center = opt("Center", 0)
        reps = opt("Replicates", 1)
        seed = opt("Seed", -1)
        if p != int(p) or not 0 <= p <= k - 2:
            raise EvalError(
                "doe_full: Fraction صحیح میان 0 و k-2 است")
        if center != int(center) or not 0 <= center <= 100:
            raise EvalError("doe_full: Center صحیح میان 0 و 100 است")
        if reps != int(reps) or not 1 <= reps <= 20:
            raise EvalError(
                "doe_full: Replicates صحیح میان 1 و 20 است")
        if seed != int(seed) or seed < -1:
            raise EvalError("doe_full: Seed صحیح نامنفی است")
        p, center, reps, seed = int(p), int(center), int(reps), int(seed)
        b = k - p  # basic factors

        # Basic full factorial in standard order (A varies fastest).
        runs = 2 ** b
        basic = np.empty((runs, b))
        for j in range(b):
            basic[:, j] = np.tile(
                np.repeat([-1.0, 1.0], 2 ** j), 2 ** (b - j - 1))

        generators = []  # list of frozensets of basic-factor indices
        if p:
            candidates = [frozenset(c) for size in range(2, b + 1)
                          for c in itertools.combinations(range(b), size)]

            def score(gen_list):
                words = []
                for mask in range(1, 1 << len(gen_list)):
                    word = set()
                    for t in range(len(gen_list)):
                        if mask & (1 << t):
                            word ^= set(gen_list[t]) | {b + t}
                    words.append(frozenset(word))
                lengths = [len(w) for w in words]
                res = min(lengths)
                # maximize resolution, minimize aberration, then
                # prefer longer words overall
                return (res, -lengths.count(res), sum(lengths))

            combos = math.comb(len(candidates), p)
            if combos <= 60000:
                best, best_score = None, None
                for combo in itertools.combinations(candidates, p):
                    s = score(list(combo))
                    if best_score is None or s > best_score:
                        best, best_score = list(combo), s
                generators = best
            else:
                chosen = []
                pool = list(candidates)
                for _ in range(p):
                    cand_best = max(pool,
                                    key=lambda c: score(chosen + [c]))
                    chosen.append(cand_best)
                    pool.remove(cand_best)
                generators = chosen

        X = np.empty((runs, k))
        X[:, :b] = basic
        for t, gen in enumerate(generators):
            X[:, b + t] = np.prod(basic[:, sorted(gen)], axis=1)

        # Defining-contrast subgroup and alias groups (main + 2FI).
        words = [frozenset()]
        for mask in range(1, 1 << p):
            word = set()
            for t in range(p):
                if mask & (1 << t):
                    word ^= set(generators[t]) | {b + t}
            words.append(frozenset(word))
        resolution = (min(len(w) for w in words[1:])
                      if p else float("inf"))
        effects = [frozenset([i]) for i in range(k)] + [
            frozenset(c) for c in itertools.combinations(range(k), 2)]
        groups = {}
        for eff in effects:
            coset = frozenset(eff ^ w for w in words)
            groups.setdefault(coset, []).append(eff)
        alias_groups = [" = ".join(_word_name(e) for e in grp)
                        for grp in groups.values() if len(grp) > 1]
        defining = "I = " + " = ".join(
            _word_name(w) for w in words[1:]) if p else "I"
        gen_str = ", ".join(
            f"{chr(ord('A') + b + t)} = {_letters(sorted(g))}"
            for t, g in enumerate(generators))

        Xfull = np.tile(X, (reps, 1))
        if center:
            Xfull = np.vstack([Xfull, np.zeros((center, k))])
        order = np.arange(1, Xfull.shape[0] + 1)
        if seed >= 0:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(Xfull.shape[0])
            Xfull = Xfull[perm]
            order = order[perm]
        # D-efficiency of the main-effects model on factorial points.
        Xm = np.column_stack([np.ones(runs), X])
        det = float(np.linalg.det(Xm.T @ Xm / runs))
        d_eff = 100.0 * det ** (1.0 / (k + 1)) if det > 0 else 0.0
        fields = ["runs", "factors", "fraction", "resolution",
                  "definingRelation", "generators", "aliasGroups",
                  "dEfficiencyMain", "standardOrder"]
        row = {"runs": num(Xfull.shape[0]), "factors": num(k),
               "fraction": num(p), "resolution": num(resolution),
               "definingRelation": defining,
               "generators": gen_str,
               "aliasGroups": CellArray([alias_groups])
               if alias_groups else CellArray([[""]]),
               "dEfficiencyMain": num(d_eff),
               "standardOrder": order.reshape(-1, 1).astype(float)}
        return multi_out(it, [Xfull, StructArray(fields, [[row]])])

    return {"doe_full": (
        doe_full,
        "[X, info] = doe_full(k, 'Fraction', p, 'Center', c, "
        "'Replicates', r, 'Seed', s)\n"
        "طرح عاملی کامل 2^k با سطوح کدشدهٔ ‎-1/+1‎ در ترتیب استاندارد "
        "Yates (عامل A تندتر می‌چرخد)؛ Fraction=p کسری منظم 2^(k-p) با "
        "مولدهایی با بیشینهٔ تفکیک‌پذیری و کمینهٔ انحراف (جست‌وجوی "
        "سراسری روی زیرمجموعه‌های مولد) می‌سازد. info رابطهٔ تعریف‌کننده، "
        "مولدها (مانند D = ABC)، تفکیک‌پذیری، گروه‌های هم‌نامی اثرهای "
        "اصلی و برهم‌کنش‌های دوبه‌دو و کارایی D مدل اثرهای اصلی را دارد. "
        "Center نقطهٔ مرکزی، Replicates تکرار و Seed تصادفی‌سازی قطعی "
        "ترتیب اجرا (با نگه‌داشتن ترتیب استاندارد در info) است.\n"
        "مثال: [X, info] = doe_full(4, 'Fraction', 1)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
