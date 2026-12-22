"""Phase 868: the 15-puzzle (and 8-puzzle), solved optimally.

puzzle15(board) takes a row-major board of length 16 (or 9 for
the 8-puzzle), tiles 1..n-1 and 0 for the blank, goal
[1 2 ... n-1 0].  Solvability is decided by inversion parity
(plus the blank row from the bottom on even-width boards).
Solvable boards are solved to optimality by A* with the
Manhattan + linear-conflict heuristic; moves lists the tiles
slid into the blank, in order.  Unsolvable boards return empty
moves with info.solvable = 0 instead of an error.  A hard cap
on expansions turns hopeless boards into a clear EvalError.
"""
import heapq


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def puzzle15(it, a):
        if len(a) != 1:
            raise EvalError(
                "puzzle15 یک ورودی می‌خواهد: "
                "[moves, info] = puzzle15(board)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("puzzle15: board بردار عددی است، نه رشته")
        arr = H["as_array"](a[0])
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError("puzzle15: board مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.size not in (9, 16):
            raise EvalError(
                "puzzle15: board برداری با طول ۱۶ (پازل ۱۵) یا "
                "۹ (پازل ۸) است")
        if arr.shape[0] == arr.shape[1] and arr.size in (9, 16):
            flat = arr.ravel()          # matrix board, row-major
        elif min(arr.shape) == 1:
            flat = arr.ravel()
        else:
            raise EvalError("puzzle15: board بردار یا ماتریس مربعی است")
        size = 4 if flat.size == 16 else 3
        n = flat.size
        if sorted(int(x) for x in flat) != list(range(n)) \
                or not np.all(flat == np.floor(flat)):
            raise EvalError(
                f"puzzle15: board جایگشتی از ۰ تا {n - 1} است "
                "(صفر جای خالی)")
        start = tuple(int(x) for x in flat)
        goal = tuple(list(range(1, n)) + [0])
        # Solvability by inversion parity.
        tiles = [t for t in start if t != 0]
        inversions = sum(1 for i in range(len(tiles))
                         for j in range(i + 1, len(tiles))
                         if tiles[i] > tiles[j])
        blank_row_from_bottom = size - (start.index(0) // size)
        if size % 2 == 1:
            solvable = inversions % 2 == 0
        else:
            solvable = (inversions + blank_row_from_bottom) % 2 == 1
        goal_pos = {t: (t - 1) // size for t in range(1, n)}
        goal_col = {t: (t - 1) % size for t in range(1, n)}

        def heuristic(state):
            manhattan = 0
            for pos, t in enumerate(state):
                if t:
                    manhattan += (abs(pos // size - goal_pos[t])
                                  + abs(pos % size - goal_col[t]))
            conflicts = 0
            for r in range(size):
                row_tiles = [state[r * size + c] for c in range(size)
                             if state[r * size + c]
                             and goal_pos[state[r * size + c]] == r]
                for i in range(len(row_tiles)):
                    for j in range(i + 1, len(row_tiles)):
                        if goal_col[row_tiles[i]] \
                                > goal_col[row_tiles[j]]:
                            conflicts += 1
            for c in range(size):
                col_tiles = [state[r * size + c] for r in range(size)
                             if state[r * size + c]
                             and goal_col[state[r * size + c]] == c]
                for i in range(len(col_tiles)):
                    for j in range(i + 1, len(col_tiles)):
                        if goal_pos[col_tiles[i]] \
                                > goal_pos[col_tiles[j]]:
                            conflicts += 1
            return manhattan, conflicts

        manhattan, conflicts = heuristic(start)
        moves = []
        expansions = 0
        if solvable and start != goal:
            cap = 600000
            # A*: heap of (f, g, state); parent map for the path.
            open_heap = [(manhattan + 2 * conflicts, 0, start)]
            g_score = {start: 0}
            parent = {start: None}
            moved_tile = {}
            found = False
            while open_heap:
                _, g, state = heapq.heappop(open_heap)
                if g > g_score.get(state, -1):
                    continue
                if state == goal:
                    found = True
                    break
                expansions += 1
                if expansions > cap:
                    raise EvalError(
                        "puzzle15: صفحه بیش از اندازه سخت است و "
                        "سقف گسترش A* گذشت")
                blank = state.index(0)
                r, c = divmod(blank, size)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < size and 0 <= nc < size):
                        continue
                    swap = nr * size + nc
                    lst = list(state)
                    lst[blank], lst[swap] = lst[swap], lst[blank]
                    nxt = tuple(lst)
                    ng = g + 1
                    if ng < g_score.get(nxt, 1 << 30):
                        g_score[nxt] = ng
                        parent[nxt] = state
                        moved_tile[nxt] = state[swap]
                        mh, cf = heuristic(nxt)
                        heapq.heappush(
                            open_heap, (ng + mh + 2 * cf, ng, nxt))
            if not found:
                raise EvalError(
                    "puzzle15: حل بهینه در سقف جست‌وجو یافت نشد")
            state = goal
            while parent[state] is not None:
                moves.append(moved_tile[state])
                state = parent[state]
            moves.reverse()
        fields = ["solvable", "manhattan", "linearConflicts",
                  "inversions", "expansions", "optimalLength", "size"]
        row = {
            "solvable": num(1 if solvable else 0),
            "manhattan": num(manhattan),
            "linearConflicts": num(conflicts),
            "inversions": num(inversions),
            "expansions": num(expansions),
            "optimalLength": num(len(moves) if solvable else -1),
            "size": num(size),
        }
        info = StructArray(fields, [[row]])
        out = (np.array([moves], dtype=float) if moves
               else np.zeros((1, 0)))
        return multi_out(it, [out, info])

    return {
        "puzzle15": (
            puzzle15,
            "[moves, info] = puzzle15(board)\n"
            "پازل ۱۵ (و پازل ۸ با طول ۹): board صفحهٔ سطر‌به‌سطر با "
            "مهره‌های ۱ تا ۱۵ و صفر جای خالی است و هدف [1 2 ... 15 0]. "
            "حل‌پذیری از زوجیت وارونگی‌ها (و سطر جای خالی از پایین "
            "در صفحهٔ زوج‌پهنا) معلوم می‌شود؛ صفحهٔ حل‌ناپذیر moves "
            "تهی و solvable صفر می‌دهد. صفحهٔ حل‌پذیر با A* و "
            "ابتکاری منهتن به‌علاوهٔ تعارض خطی بهینه حل می‌شود و "
            "moves مهره‌هایی است که به ترتیب در جای خالی لغزیده‌اند. "
            "info فاصلهٔ منهتن، تعارض‌های خطی، وارونگی‌ها، شمار "
            "گسترش‌ها و طول بهینه را می‌دهد.\n"
            "مثال: [moves, info] = puzzle15([1 2 3 4 5 6 7 8 9 10 "
            "11 12 13 14 0 15])",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
