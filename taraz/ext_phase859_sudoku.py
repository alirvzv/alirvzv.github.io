"""Phase 859: sudoku -- Sudoku solver, counter and generator.

Solving is backtracking with bitmask row/column/box occupancy
and minimum-remaining-values cell choice; solutions are counted
up to a cap (default 2) so uniqueness is certified, not assumed.
Contradictory givens are an error; a consistent but unsolvable
puzzle returns zeros with nSolutions 0.  sudoku('generate',
seed, targetGivens) builds a full grid by randomised
backtracking under a fixed seed, then removes cells in random
order while the puzzle stays uniquely solvable, returning the
puzzle with its solution in info.
"""
import math
import random


def _solve_count(grid, cap, rng=None):
    """grid: list of 81 ints.  Returns (solutions, nodes)."""
    rows = [0] * 9
    cols = [0] * 9
    boxes = [0] * 9
    blanks = []
    for idx, val in enumerate(grid):
        r, c = divmod(idx, 9)
        if val:
            bit = 1 << val
            rows[r] |= bit
            cols[c] |= bit
            boxes[(r // 3) * 3 + c // 3] |= bit
        else:
            blanks.append(idx)
    solutions = []
    nodes = [0]
    full = (1 << 10) - 2  # bits 1..9

    def search(remaining):
        if len(solutions) >= cap:
            return
        if not remaining:
            solutions.append(list(grid))
            return
        # MRV: blank with fewest candidates.
        best_i, best_cands = None, None
        for pos, idx in enumerate(remaining):
            r, c = divmod(idx, 9)
            used = rows[r] | cols[c] | boxes[(r // 3) * 3 + c // 3]
            cands = full & ~used
            count = bin(cands).count("1")
            if count == 0:
                return
            if best_cands is None or count < bin(best_cands).count("1"):
                best_i, best_cands = pos, cands
                if count == 1:
                    break
        idx = remaining[best_i]
        rest = remaining[:best_i] + remaining[best_i + 1:]
        r, c = divmod(idx, 9)
        b = (r // 3) * 3 + c // 3
        digits = [d for d in range(1, 10) if best_cands >> d & 1]
        if rng is not None:
            rng.shuffle(digits)
        for d in digits:
            nodes[0] += 1
            bit = 1 << d
            grid[idx] = d
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            search(rest)
            rows[r] &= ~bit
            cols[c] &= ~bit
            boxes[b] &= ~bit
            grid[idx] = 0
            if len(solutions) >= cap:
                return

    search(blanks)
    return solutions, nodes[0]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def check_givens(grid):
        for unit in range(9):
            for cells in (
                    [unit * 9 + c for c in range(9)],
                    [r * 9 + unit for r in range(9)],
                    [((unit // 3) * 3 + dr) * 9
                     + (unit % 3) * 3 + dc
                     for dr in range(3) for dc in range(3)]):
                seen = [grid[i] for i in cells if grid[i]]
                if len(seen) != len(set(seen)):
                    raise EvalError(
                        "sudoku: داده‌های آغازین در یک سطر، ستون یا "
                        "جعبه تکرار دارند")

    def sudoku(it, a):
        if a and H["text_of"](a[0]) is not None:
            if H["text_of"](a[0]).strip().lower() != "generate":
                raise EvalError("sudoku: تنها گزینهٔ متنی "
                                "'generate' است")
            if not 1 <= len(a) <= 3:
                raise EvalError(
                    "sudoku: شیوهٔ تولید: [puzzle, info] = "
                    "sudoku('generate', seed, targetGivens)")
            seed, target = 1, 32
            if len(a) > 1:
                try:
                    seed = float(H["scalar"](a[1]))
                except Exception:
                    raise EvalError("sudoku: seed عدد صحیح است") \
                        from None
                if seed != int(seed) or not 0 <= seed <= 2 ** 31 - 1:
                    raise EvalError("sudoku: seed عدد صحیح نامنفی "
                                    "است")
                seed = int(seed)
            if len(a) > 2:
                try:
                    target = float(H["scalar"](a[2]))
                except Exception:
                    raise EvalError("sudoku: targetGivens عدد صحیح "
                                    "است") from None
                if target != int(target) or not 17 <= target <= 81:
                    raise EvalError("sudoku: targetGivens میان ۱۷ و "
                                    "۸۱ است")
                target = int(target)
            rng = random.Random(seed)
            full_grid, _ = _solve_count([0] * 81, 1, rng)
            solution = full_grid[0]
            puzzle = list(solution)
            order = list(range(81))
            rng.shuffle(order)
            givens = 81
            for idx in order:
                if givens <= target:
                    break
                saved = puzzle[idx]
                puzzle[idx] = 0
                sols, _ = _solve_count(list(puzzle), 2)
                if len(sols) != 1:
                    puzzle[idx] = saved
                else:
                    givens -= 1
            fields = ["solution", "givens", "unique", "seed",
                      "targetGivens"]
            info = StructArray(fields, [[{
                "solution": np.array(solution, dtype=float)
                .reshape(9, 9),
                "givens": num(givens),
                "unique": num(1),
                "seed": num(seed),
                "targetGivens": num(target),
            }]])
            return multi_out(it, [np.array(puzzle, dtype=float)
                                  .reshape(9, 9), info])
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "sudoku یک یا دو ورودی می‌خواهد: "
                "[solution, info] = sudoku(puzzle, cap)")
        try:
            arr = np.asarray(H["as_array"](a[0]), dtype=float)
        except Exception:
            raise EvalError("sudoku: puzzle ماتریس ۹ در ۹ است") \
                from None
        if arr.shape != (9, 9):
            raise EvalError("sudoku: puzzle ماتریس ۹ در ۹ است "
                            "(صفر یعنی خانهٔ خالی)")
        if np.any(arr != np.round(arr)) or arr.min() < 0 \
                or arr.max() > 9:
            raise EvalError("sudoku: هر خانه عدد صحیح میان ۰ و ۹ "
                            "است")
        cap = 2
        if len(a) == 2:
            try:
                cap = float(H["scalar"](a[1]))
            except Exception:
                raise EvalError("sudoku: cap عدد صحیح است") from None
            if cap != int(cap) or not 1 <= cap <= 1000:
                raise EvalError("sudoku: cap میان ۱ و ۱۰۰۰ است")
            cap = int(cap)
        grid = [int(v) for v in arr.ravel()]
        check_givens(grid)
        givens = sum(1 for v in grid if v)
        solutions, nodes = _solve_count(list(grid), cap)
        solution = solutions[0] if solutions else [0] * 81
        fields = ["nSolutions", "unique", "givens", "nodes", "cap"]
        info = StructArray(fields, [[{
            "nSolutions": num(len(solutions)),
            "unique": num(1 if len(solutions) == 1 else 0),
            "givens": num(givens),
            "nodes": num(nodes),
            "cap": num(cap),
        }]])
        return multi_out(it, [np.array(solution, dtype=float)
                              .reshape(9, 9), info])

    return {"sudoku": (
        sudoku,
        "[solution, info] = sudoku(puzzle, cap)  یا  "
        "[puzzle, info] = sudoku('generate', seed, targetGivens)\n"
        "حل‌کنندهٔ سودوکو با پس‌گرد و انتخاب خانهٔ کمینه‌گزینه "
        "(MRV) روی نقاب‌های بیتی سطر/ستون/جعبه: puzzle ماتریس ۹ "
        "در ۹ است با صفر برای خانهٔ خالی؛ پاسخ‌ها تا سقف cap "
        "(پیش‌فرض ۲) شمرده می‌شوند تا یکتایی گواهی شود نه فرض. "
        "داده‌های متناقض خطاست و معمای بی‌پاسخ صفر با "
        "nSolutions صفر برمی‌گرداند. با 'generate' شبکهٔ کامل با "
        "بذر ثابت ساخته و خانه‌ها چنان برداشته می‌شوند که پاسخ "
        "یکتا بماند؛ info.solution پاسخ معمای ساخته‌شده است.\n"
        "مثال: [puzzle, info] = sudoku('generate', 7, 36)",
        (-1, 2), "ورزش و بازی")}
