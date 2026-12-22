"""Phase 645: string distances (stringdist).

Six metrics behind one interface: 'levenshtein', 'damerau' (true
Damerau-Levenshtein, Lowrance-Wagner, so ca -> abc costs 2),
'jaro', 'jarowinkler' (prefix boost 0.1, max prefix 4, boost only
above the 0.7 threshold), 'hamming' and 'lcs' (insert/delete-only
distance).  [dist, sim] always reports both: for the Jaro family
dist = 1 - sim, for edit metrics sim = 1 - dist / max length.
Two cellstr inputs give the full pairwise distance matrix.
"""
import math

_METHODS = ("levenshtein", "damerau", "jaro", "jarowinkler",
            "hamming", "lcs")
_MAX_LEN = 10000


def _levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _damerau(a, b):
    # True Damerau-Levenshtein (unrestricted transpositions).
    la, lb = len(a), len(b)
    inf = la + lb
    d = [[0] * (lb + 2) for _ in range(la + 2)]
    d[0][0] = inf
    for i in range(la + 1):
        d[i + 1][0] = inf
        d[i + 1][1] = i
    for j in range(lb + 1):
        d[0][j + 1] = inf
        d[1][j + 1] = j
    last_row = {}
    for i in range(1, la + 1):
        last_col = 0
        for j in range(1, lb + 1):
            i1 = last_row.get(b[j - 1], 0)
            j1 = last_col
            cost = 1
            if a[i - 1] == b[j - 1]:
                cost = 0
                last_col = j
            d[i + 1][j + 1] = min(
                d[i][j] + cost,                    # substitution
                d[i + 1][j] + 1,                   # insertion
                d[i][j + 1] + 1,                   # deletion
                d[i1][j1] + (i - i1 - 1) + 1 + (j - j1 - 1))
        last_row[a[i - 1]] = i
    return d[la + 1][lb + 1]


def _jaro(a, b):
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if not la or not lb:
        return 0.0
    match_dist = max(la, lb) // 2 - 1
    if match_dist < 0:
        match_dist = 0
    a_flags = [False] * la
    b_flags = [False] * lb
    matches = 0
    for i in range(la):
        lo = max(0, i - match_dist)
        hi = min(lb, i + match_dist + 1)
        for j in range(lo, hi):
            if not b_flags[j] and a[i] == b[j]:
                a_flags[i] = b_flags[j] = True
                matches += 1
                break
    if not matches:
        return 0.0
    transpositions = 0
    j = 0
    for i in range(la):
        if a_flags[i]:
            while not b_flags[j]:
                j += 1
            if a[i] != b[j]:
                transpositions += 1
            j += 1
    transpositions //= 2
    return (matches / la + matches / lb
            + (matches - transpositions) / matches) / 3.0


def _jarowinkler(a, b):
    j = _jaro(a, b)
    if j > 0.7:
        prefix = 0
        for ca, cb in zip(a, b):
            if ca == cb and prefix < 4:
                prefix += 1
            else:
                break
        j += prefix * 0.1 * (1 - j)
    return j


def _lcs_len(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0]
        for j, cb in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if ca == cb
                       else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    CellArray = H["CellArray"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def one_pair(a, b, method):
        if method == "jaro":
            sim = _jaro(a, b)
            return 1.0 - sim, sim
        if method == "jarowinkler":
            sim = _jarowinkler(a, b)
            return 1.0 - sim, sim
        if method == "hamming":
            if len(a) != len(b):
                raise EvalError("stringdist: فاصلهٔ همینگ دو رشتهٔ "
                                "هم‌طول می‌خواهد")
            dist = sum(1 for x, y in zip(a, b) if x != y)
        elif method == "damerau":
            dist = _damerau(a, b)
        elif method == "lcs":
            dist = len(a) + len(b) - 2 * _lcs_len(a, b)
        else:
            dist = _levenshtein(a, b)
        longest = max(len(a), len(b))
        sim = 1.0 if longest == 0 else 1.0 - dist / longest
        return float(dist), sim

    def stringdist(it, a):
        if not 2 <= len(a) <= 4:
            raise EvalError("stringdist دو رشته و روش می‌خواهد: "
                            "[dist, sim, info] = stringdist(a, b, "
                            "'jarowinkler')")
        method = "levenshtein"
        ignore_case = False
        for item in a[2:]:
            t = H["text_of"](item)
            if t is not None and t.strip().lower() in _METHODS:
                method = t.strip().lower()
            elif t is not None and t.strip().lower() in (
                    "ignorecase", "i"):
                ignore_case = True
            else:
                try:
                    ignore_case = bool(H["scalar"](item))
                except EvalError:
                    raise EvalError(
                        "stringdist: روش یکی از levenshtein و "
                        "damerau و jaro و jarowinkler و hamming و "
                        "lcs است") from None

        def prep(s):
            if len(s) > _MAX_LEN:
                raise EvalError("stringdist: رشته بیش از 10000 "
                                "نویسه است")
            return s.lower() if ignore_case else s

        def texts(v):
            if isinstance(v, CellArray):
                items = v.flat_column_major()
            elif isinstance(v, H["StringArray"]):
                items = v.flat_column_major()
            else:
                return None
            out = []
            for item in items:
                t = H["text_of"](item)
                if t is None:
                    raise EvalError("stringdist: هر عضو cellstr "
                                    "رشته است")
                out.append(prep(t))
            return out

        list_a, list_b = texts(a[0]), texts(a[1])
        if list_a is not None or list_b is not None:
            if list_a is None or list_b is None:
                raise EvalError("stringdist: هر دو ورودی cellstr یا "
                                "هر دو رشته باشند")
            if not list_a or not list_b:
                raise EvalError("stringdist: فهرست خالی پذیرفته نیست")
            if len(list_a) * len(list_b) > 100000:
                raise EvalError("stringdist: ماتریس زوجی بیش از "
                                "100000 خانه است")
            D = np.zeros((len(list_a), len(list_b)))
            S = np.zeros_like(D)
            for i, x in enumerate(list_a):
                for j, y in enumerate(list_b):
                    D[i, j], S[i, j] = one_pair(x, y, method)
            info = StructArray(["method"],
                               [[{"method": method}]])
            return multi_out(it, [D, S, info])
        x, y = H["text_of"](a[0]), H["text_of"](a[1])
        if x is None or y is None:
            raise EvalError("stringdist: ورودی‌ها رشته یا cellstr‌اند")
        dist, sim = one_pair(prep(x), prep(y), method)
        info = StructArray(
            ["method", "lenA", "lenB"],
            [[{"method": method, "lenA": num(len(x)),
               "lenB": num(len(y))}]])
        return multi_out(it, [num(dist), num(sim), info])

    return {"stringdist": (
        stringdist,
        "[dist, sim, info] = stringdist(a, b, method)\n"
        "فاصلهٔ رشته با شش سنجه: levenshtein و damerau (دامراو-"
        "لونشتاین راستین با جابه‌جایی) و jaro و jarowinkler (تقویت "
        "پیشوند مشترک) و hamming و lcs؛ همیشه هر دو dist و sim "
        "برمی‌گردد و دو cellstr ماتریس فاصلهٔ زوجی می‌سازند. گزینهٔ "
        "'ignorecase' بزرگی حروف را نادیده می‌گیرد.\n"
        "مثال: [dist, sim] = stringdist('MARTHA', 'MARHTA', "
        "'jarowinkler')",
        (-1, 3), "متن و رشته")}
