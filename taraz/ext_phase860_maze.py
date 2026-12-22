"""Phase 860: maze -- perfect-maze generation and shortest path.

Generation by randomised depth-first carving ('backtracker') or
randomised Prim ('prim') under a fixed seed produces a perfect
maze: the passage graph is a spanning tree, so exactly one path
joins any two cells.  The grid holds wall bitmasks per cell
(1=north, 2=east, 4=south, 8=west).  info.path is the BFS
shortest path from (1,1) to (rows,cols) as [row col] rows,
info.ascii an ASCII rendering with the path marked, and
info.passages the passage count (cells-1 for a perfect maze).
maze(wallGrid, 'solve') solves a supplied wall grid instead and
errors when no path exists.
"""
from collections import deque

_DIRS = [(-1, 0, 1, 4), (0, 1, 2, 8), (1, 0, 4, 1), (0, -1, 8, 2)]


def _solve(walls, rows, cols):
    start, goal = (0, 0), (rows - 1, cols - 1)
    prev = {start: None}
    queue = deque([start])
    while queue:
        r, c = queue.popleft()
        for dr, dc, bit, _ in _DIRS:
            if walls[r][c] & bit:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols \
                    and (nr, nc) not in prev:
                prev[(nr, nc)] = (r, c)
                queue.append((nr, nc))
    if goal not in prev:
        return None, len(prev)
    path = []
    cur = goal
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    return path[::-1], len(prev)


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def maze(it, a):
        if not 1 <= len(a) <= 4:
            raise EvalError(
                "maze یک تا چهار ورودی می‌خواهد: "
                "[grid, info] = maze(rows, cols, seed, algorithm) "
                "یا [grid, info] = maze(wallGrid, 'solve')")
        solve_mode = len(a) > 1 and H["text_of"](a[1]) is not None
        if solve_mode:
            if H["text_of"](a[1]).strip().lower() != "solve" \
                    or len(a) != 2:
                raise EvalError("maze: شیوهٔ حل: [grid, info] = "
                                "maze(wallGrid, 'solve')")
            try:
                arr = np.asarray(H["as_array"](a[0]), dtype=float)
            except Exception:
                raise EvalError("maze: wallGrid ماتریس عددی است") \
                    from None
            if arr.ndim != 2 or min(arr.shape) < 1 \
                    or max(arr.shape) > 500:
                raise EvalError("maze: wallGrid ماتریس ناتهی با "
                                "ابعاد دست‌کم ۵۰۰ است")
            if np.any(arr != np.round(arr)) or arr.min() < 0 \
                    or arr.max() > 15:
                raise EvalError("maze: هر نقاب دیوار عدد صحیح "
                                "میان ۰ و ۱۵ است")
            walls = [[int(v) for v in row] for row in arr]
            rows, cols = arr.shape
            algorithm, seed = "solve", 0
        else:
            dims = []
            for idx, name in ((0, "rows"), (1, "cols")):
                if len(a) <= idx:
                    raise EvalError("maze: rows و cols هر دو "
                                    "می‌آیند")
                try:
                    val = float(H["scalar"](a[idx]))
                except Exception:
                    raise EvalError(f"maze: {name} عدد صحیح است") \
                        from None
                if val != int(val) or not 2 <= val <= 200:
                    raise EvalError(f"maze: {name} عدد صحیح میان ۲ "
                                    "و ۲۰۰ است")
                dims.append(int(val))
            rows, cols = dims
            seed = 1
            algorithm = "backtracker"
            if len(a) > 2:
                try:
                    seed = float(H["scalar"](a[2]))
                except Exception:
                    raise EvalError("maze: seed عدد صحیح است") \
                        from None
                if seed != int(seed) or not 0 <= seed <= 2 ** 31 - 1:
                    raise EvalError("maze: seed عدد صحیح نامنفی "
                                    "است")
                seed = int(seed)
            if len(a) > 3:
                text = H["text_of"](a[3])
                if text is None or text.strip().lower() not in (
                        "backtracker", "prim"):
                    raise EvalError("maze: algorithm یکی از "
                                    "'backtracker' و 'prim' است")
                algorithm = text.strip().lower()
            rng = np.random.default_rng(seed)
            walls = [[15] * cols for _ in range(rows)]
            visited = [[False] * cols for _ in range(rows)]

            def carve(r, c, nr, nc, bit, opp_bit):
                walls[r][c] &= ~bit
                walls[nr][nc] &= ~opp_bit

            if algorithm == "backtracker":
                stack = [(0, 0)]
                visited[0][0] = True
                while stack:
                    r, c = stack[-1]
                    options = []
                    for dr, dc, bit, opp_bit in _DIRS:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < rows and 0 <= nc < cols \
                                and not visited[nr][nc]:
                            options.append((nr, nc, bit, opp_bit))
                    if not options:
                        stack.pop()
                        continue
                    nr, nc, bit, opp_bit = options[
                        int(rng.integers(len(options)))]
                    carve(r, c, nr, nc, bit, opp_bit)
                    visited[nr][nc] = True
                    stack.append((nr, nc))
            else:  # randomised Prim
                visited[0][0] = True
                frontier = [(0, 0, dr, dc, bit, opp_bit)
                            for dr, dc, bit, opp_bit in _DIRS
                            if 0 <= dr < rows and 0 <= dc < cols]
                while frontier:
                    k = int(rng.integers(len(frontier)))
                    r, c, dr, dc, bit, opp_bit = frontier.pop(k)
                    nr, nc = r + dr, c + dc
                    if visited[nr][nc]:
                        continue
                    carve(r, c, nr, nc, bit, opp_bit)
                    visited[nr][nc] = True
                    for ddr, ddc, b, ob in _DIRS:
                        tr, tc = nr + ddr, nc + ddc
                        if 0 <= tr < rows and 0 <= tc < cols \
                                and not visited[tr][tc]:
                            frontier.append((nr, nc, ddr, ddc, b, ob))
        path, reached = _solve(walls, rows, cols)
        if path is None:
            raise EvalError("maze: هیچ مسیری از (۱,۱) به گوشهٔ "
                            "مقابل نیست")
        passages = 0
        for r in range(rows):
            for c in range(cols):
                if not walls[r][c] & 2 and c + 1 < cols:
                    passages += 1
                if not walls[r][c] & 4 and r + 1 < rows:
                    passages += 1
        on_path = set(path)
        lines = []
        for r in range(rows):
            top = ""
            mid = ""
            for c in range(cols):
                top += "+" + ("---" if walls[r][c] & 1 else "   ")
                mid += ("|" if walls[r][c] & 8 else " ") \
                    + (" * " if (r, c) in on_path else "   ")
            lines.append(top + "+")
            lines.append(mid + ("|" if walls[r][cols - 1] & 2
                                else " "))
        bottom = "".join(
            "+" + ("---" if walls[rows - 1][c] & 4 else "   ")
            for c in range(cols)) + "+"
        lines.append(bottom)
        fields = ["path", "pathLength", "passages", "cells",
                  "perfect", "reached", "ascii", "algorithm", "seed"]
        info = StructArray(fields, [[{
            "path": np.array([[r + 1, c + 1] for r, c in path],
                             dtype=float),
            "pathLength": num(len(path) - 1),
            "passages": num(passages),
            "cells": num(rows * cols),
            "perfect": num(1 if passages == rows * cols - 1
                           and reached == rows * cols else 0),
            "reached": num(reached),
            "ascii": CellArray([[line] for line in lines]),
            "algorithm": algorithm,
            "seed": num(seed),
        }]])
        return multi_out(it, [np.array(walls, dtype=float), info])

    return {"maze": (
        maze,
        "[grid, info] = maze(rows, cols, seed, algorithm)  یا  "
        "[grid, info] = maze(wallGrid, 'solve')\n"
        "تولید و حل هزارتوی کامل: تولید با کنده‌کاری پس‌گرد "
        "تصادفی ('backtracker') یا پریم تصادفی ('prim') و بذر "
        "ثابت است و گراف گذرها درخت پوشاست، پس میان هر دو خانه "
        "دقیقاً یک مسیر هست. grid نقاب دیوار هر خانه است "
        "(۱ شمال، ۲ شرق، ۴ جنوب، ۸ غرب). info.path کوتاه‌ترین "
        "مسیر BFS از (۱,۱) تا گوشهٔ مقابل به صورت سطرهای "
        "[row col]، info.ascii رسم متنی با مسیر نشانه‌دار و "
        "شمار گذرها (در هزارتوی کامل cells-1) را می‌دهد. با "
        "wallGrid و 'solve' هزارتوی داده‌شده حل می‌شود و نبود "
        "مسیر خطاست.\n"
        "مثال: [grid, info] = maze(12, 16, 7, 'prim')",
        (-1, 2), "ورزش و بازی")}
