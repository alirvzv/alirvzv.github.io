"""Phase 932: coverage-guided fuzzing (covfuzz).

covfuzz(target, seeds, ...) runs an AFL-style loop: target(bytes)
returns a coverage vector (hit counts per edge/branch; logicals
count as 0/1), inputs are byte vectors (doubles 0..255), and a
mutated input joins the corpus only when it discovers a new
(edge, hit-count bucket) pair -- buckets 1, 2, 3, 4-7, 8-15,
16-31, 32-63, 64+ as in AFL.  Parents are chosen with energy
favouring rarely-picked, short corpus entries; mutations are bit
flips, byte sets, +-1 steps, insertions, deletions and splices.
Inputs that make target throw are recorded as crashes, apart
from the corpus.  A fixed Seed makes the whole run reproducible.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    ERRORS = (EvalError, IndexError, ZeroDivisionError,
              OverflowError, ValueError, TypeError, KeyError)

    def num(x):
        return np.array([[float(x)]])

    def bucket(count):
        if count <= 0:
            return 0
        if count == 1:
            return 1
        if count == 2:
            return 2
        if count == 3:
            return 3
        if count < 8:
            return 4
        if count < 16:
            return 5
        if count < 32:
            return 6
        if count < 64:
            return 7
        return 8

    def opt_int(opts, key, default, lo, hi):
        if key not in opts:
            return default
        arr = H["as_array"](opts[key])
        if np.iscomplexobj(arr) or arr.size != 1:
            raise EvalError(f"covfuzz: {key} عدد صحیح است")
        v = float(arr.ravel()[0])
        if v != int(v) or not lo <= v <= hi:
            raise EvalError(
                f"covfuzz: {key} عدد صحیح میان {lo} و {hi} است")
        return int(v)

    def covfuzz(it, a):
        if len(a) < 2:
            raise EvalError(
                "covfuzz دو ورودی می‌خواهد: [corpus, info] = "
                "covfuzz(target, seeds, 'Iters', n, 'Seed', s)")
        target = a[0]
        if not isinstance(target, str) and not (
                hasattr(target, "params")
                or hasattr(target, "name")):
            raise EvalError(
                "covfuzz: target دستگیرهٔ تابع (@f) یا نام تابع "
                "است؛ بردار پوشش هر ورودی بایتی را می‌دهد")
        opts = H["name_value"](
            "covfuzz", list(a[2:]),
            ["Iters", "Seed", "MaxLen"]) if len(a) > 2 else {}
        iters = opt_int(opts, "Iters", 2000, 0, 1000000)
        seed = opt_int(opts, "Seed", 1, 0, 2 ** 31 - 1)
        max_len = opt_int(opts, "MaxLen", 64, 1, 4096)

        if H["text_of"](a[1]) is not None:
            raise EvalError("covfuzz: seeds ماتریس بایت‌هاست")
        seed_arr = H["as_array"](a[1])
        if np.iscomplexobj(seed_arr):
            raise EvalError("covfuzz: seeds مختلط نیست")
        seed_arr = np.asarray(seed_arr, dtype=float)
        if seed_arr.ndim != 2 or seed_arr.size == 0:
            raise EvalError(
                "covfuzz: seeds ماتریس ناتهی است (هر سطر یک بذر)")
        if seed_arr.shape[0] > 10000 or seed_arr.shape[1] > max_len:
            raise EvalError("covfuzz: بذرها بیش از اندازه‌اند")
        if not np.all(np.isfinite(seed_arr)) or np.any(
                seed_arr != np.round(seed_arr)) or np.any(
                seed_arr < 0) or np.any(seed_arr > 255):
            raise EvalError(
                "covfuzz: هر بذر بردار بایت‌های صحیح 0 تا 255 است")
        seeds = [[int(v) for v in row] for row in seed_arr]

        def evaluate(data):
            """Coverage counts, or None when target throws."""
            arg = np.array([data], dtype=float)
            try:
                if isinstance(target, str):
                    out = it.call_named(target, [arg], 1)
                else:
                    out = it.call_handle(target, [arg], 1)
            except ERRORS:
                return None
            if H["text_of"](out) is not None:
                raise EvalError(
                    "covfuzz: target بردار پوشش عددی می‌دهد")
            arr = H["as_array"](out)
            if np.iscomplexobj(arr) or arr.ndim != 2 \
                    or min(arr.shape) != 1 or arr.size == 0:
                raise EvalError(
                    "covfuzz: target بردار پوشش عددی ناتهی می‌دهد")
            arr = np.asarray(arr, dtype=float).ravel()
            if not np.all(np.isfinite(arr)) or np.any(arr < 0):
                raise EvalError(
                    "covfuzz: شمارش پوشش نامنفی و متناهی است")
            if arr.size > 1000000:
                raise EvalError("covfuzz: بردار پوشش بیش از اندازه است")
            return arr

        seen_pairs = set()
        covered = {}          # edge index -> max count seen
        cov_len = [0]         # longest coverage vector seen
        corpus = []           # list of byte lists
        chosen = []           # times each corpus entry was parent
        crashes = []
        crash_keys = set()
        discoveries = []      # iteration of each corpus addition

        def novelty(counts):
            fresh = []
            for idx, c in enumerate(counts):
                b = bucket(c)
                if b and (idx, b) not in seen_pairs:
                    fresh.append((idx, b))
            return fresh

        def absorb(data, counts, when):
            cov_len[0] = max(cov_len[0], len(counts))
            fresh = novelty(counts)
            for idx, c in enumerate(counts):
                if c > covered.get(idx, 0):
                    covered[idx] = float(c)
            if not fresh:
                return False
            seen_pairs.update(fresh)
            corpus.append(list(data))
            chosen.append(0)
            discoveries.append(when)
            return True

        def record_crash(data):
            key = tuple(data)
            if key not in crash_keys and len(crashes) < 1000:
                crash_keys.add(key)
                crashes.append(list(data))

        n_seed_ok = 0
        for s in seeds:
            counts = evaluate(s)
            if counts is None:
                record_crash(s)
            else:
                n_seed_ok += 1
                absorb(s, counts, 0)
        if n_seed_ok == 0:
            raise EvalError(
                "covfuzz: target روی همهٔ بذرها خطا داد؛ پوشش "
                "بذری برای آغاز نیست")
        if not corpus:
            raise EvalError(
                "covfuzz: بذرها هیچ پوششی ندادند (بردار صفر)")

        rng = np.random.default_rng(seed)

        def mutate(data):
            data = list(data)
            op = int(rng.integers(0, 6))
            if op == 0:                      # bit flip
                i = int(rng.integers(0, len(data)))
                data[i] ^= 1 << int(rng.integers(0, 8))
            elif op == 1:                    # random byte
                i = int(rng.integers(0, len(data)))
                data[i] = int(rng.integers(0, 256))
            elif op == 2:                    # +-1 step
                i = int(rng.integers(0, len(data)))
                step = 1 if rng.random() < 0.5 else -1
                data[i] = (data[i] + step) % 256
            elif op == 3 and len(data) < max_len:   # insert
                i = int(rng.integers(0, len(data) + 1))
                data.insert(i, int(rng.integers(0, 256)))
            elif op == 4 and len(data) > 1:         # delete
                i = int(rng.integers(0, len(data)))
                del data[i]
            elif len(corpus) > 1:                   # splice
                other = corpus[int(rng.integers(0, len(corpus)))]
                cut_a = int(rng.integers(0, len(data) + 1))
                cut_b = int(rng.integers(0, len(other) + 1))
                data = data[:cut_a] + other[cut_b:]
                data = data[:max_len] or data[:1]
            else:
                i = int(rng.integers(0, len(data)))
                data[i] = int(rng.integers(0, 256))
            return data[:max_len] or [0]

        for step in range(1, iters + 1):
            weights = np.array(
                [1.0 / (1.0 + chosen[i]) / (1.0 + len(corpus[i]))
                 for i in range(len(corpus))])
            weights = weights / weights.sum()
            parent = int(rng.choice(len(corpus), p=weights))
            chosen[parent] += 1
            child = mutate(corpus[parent])
            counts = evaluate(child)
            if counts is None:
                record_crash(child)
            else:
                absorb(child, counts, step)

        coverage = np.zeros((1, cov_len[0]))
        for idx, c in covered.items():
            coverage[0, idx] = c
        fields = ["nIters", "corpusSize", "coverageCount",
                  "coverage", "discoveries", "crashes", "nCrashes",
                  "seed"]
        row = {
            "nIters": num(iters),
            "corpusSize": num(len(corpus)),
            "coverageCount": num(len(covered)),
            "coverage": coverage,
            "discoveries": np.array([discoveries], dtype=float),
            "crashes": CellArray(
                [[np.array([c], dtype=float)] for c in crashes])
            if crashes else CellArray([[]]),
            "nCrashes": num(len(crashes)),
            "seed": num(seed),
        }
        info = StructArray(fields, [[row]])
        corpus_cell = CellArray(
            [[np.array([c], dtype=float)] for c in corpus])
        return multi_out(it, [corpus_cell, info])

    help_text = (
        "[corpus, info] = covfuzz(target, seeds, 'Iters', n, "
        "'Seed', s, 'MaxLen', m)\n"
        "فازینگ پوشش‌محور به سبک AFL: target بردار بایت‌ها (عددهای "
        "صحیح 0 تا 255) را می‌گیرد و بردار پوشش می‌دهد (شمارش برخورد "
        "هر یال یا شاخه؛ منطقی صفر و یک شمرده می‌شود). ورودی جهش‌یافته "
        "تنها آنگاه به پیکره (corpus) می‌پیوندد که جفت تازه‌ای از "
        "(یال، سطل شمارش) کشف کند ــ سطل‌ها 1 و 2 و 3 و 4-7 و 8-15 و "
        "16-31 و 32-63 و 64 به بالا. والد با انرژی برگزیده می‌شود که "
        "ورودی‌های کم‌برگزیده و کوتاه را ترجیح می‌دهد و جهش‌ها وارونهٔ "
        "بیت، بایت تصادفی، گام یک‌تایی، درج، حذف و پیوند دو ورودی‌اند. "
        "ورودی‌ای که target را به خطا بیندازد جداگانه در crashes ثبت "
        "می‌شود. بذر Seed اجرای کامل را تکرارپذیر می‌کند و info شمار "
        "تکرار، اندازهٔ پیکره، یال‌های پوشیده، بردار پوشش انباشته و "
        "تکرار هر کشف را دارد.\n"
        "مثال: [corpus, info] = covfuzz(@(b) [b(1) == 65, "
        "numel(b) > 2 && b(2) == 66, sum(b) > 200], [65 0], "
        "'Iters', 500, 'Seed', 1)")
    return {"covfuzz": (covfuzz, help_text, (-1, 2),
                        "آزمون و راستی‌آزمایی")}
