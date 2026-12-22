"""Phase 965: fuzzy help search (fuzzyhelp).

Ranks every builtin name against a query: exact match 100, prefix
90 minus the length gap, substring 75, subsequence 60, otherwise
Levenshtein similarity.  Ties break alphabetically, so results are
fully deterministic.  This is the 'did you mean' engine behind a
mistyped function name.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def levenshtein(a, b):
        if len(a) < len(b):
            a, b = b, a
        previous = list(range(len(b) + 1))
        for i, ca in enumerate(a, start=1):
            current = [i]
            for j, cb in enumerate(b, start=1):
                current.append(min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (0 if ca == cb else 1)))
            previous = current
        return previous[-1]

    def is_subsequence(needle, haystack):
        it = iter(haystack)
        return all(ch in it for ch in needle)

    def score(query, name):
        q, n = query.lower(), name.lower()
        if q == n:
            return 100.0
        if n.startswith(q):
            return 90.0 - (len(n) - len(q))
        if q in n:
            return 75.0
        if is_subsequence(q, n):
            return 60.0
        distance = levenshtein(q, n)
        return 100.0 * (1.0 - distance / max(len(q), len(n)))

    def fuzzyhelp(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "fuzzyhelp یک یا دو ورودی می‌خواهد: "
                "[names, info] = fuzzyhelp('zero', 3)")
        query = H["text_of"](a[0])
        if query is None or not query.strip():
            raise EvalError("fuzzyhelp: پرسمان متنی ناتهی است")
        query = query.strip()
        if len(query) > 100:
            raise EvalError("fuzzyhelp: پرسمان بیش از اندازه بلند است")
        k = 10
        if len(a) == 2:
            if H["text_of"](a[1]) is not None:
                raise EvalError("fuzzyhelp: شمار نتایج عددی است")
            arr = H["as_array"](a[1])
            if np.iscomplexobj(arr) or arr.size != 1:
                raise EvalError("fuzzyhelp: شمار نتایج اسکالر است")
            raw = float(np.asarray(arr, dtype=float).ravel()[0])
            if raw != int(raw) or not 1 <= raw <= 50:
                raise EvalError(
                    "fuzzyhelp: شمار نتایج عدد صحیح ۱ تا ۵۰ است")
            k = int(raw)
        import mr
        ranked = sorted(
            ((score(query, name), name) for name in mr.BUILTIN_HELP),
            key=lambda pair: (-pair[0], pair[1]))
        top = ranked[:k]
        fields = ["scores", "query", "nSearched", "bestScore"]
        row = {
            "scores": np.array([[s] for s, _ in top], dtype=float),
            "query": query,
            "nSearched": num(len(ranked)),
            "bestScore": num(top[0][0] if top else 0.0),
        }
        info = StructArray(fields, [[row]])
        names = CellArray([[name] for _, name in top])
        return multi_out(it, [names, info])

    return {
        "fuzzyhelp": (
            fuzzyhelp,
            "[names, info] = fuzzyhelp(query, k)\n"
            "جست‌وجوی فازی در نام همهٔ توابع داخلی: تطابق دقیق ۱۰۰، "
            "پیشوند ۹۰ منهای اختلاف طول، زیررشته ۷۵، زیردنباله ۶۰ "
            "و در غیر این صورت شباهت لونشتاین؛ تساوی‌ها الفبایی "
            "شکسته می‌شوند تا نتیجه کاملاً قطعی باشد. موتور «منظورت "
            "این بود؟» برای نام اشتباه تایپ‌شده است.\n"
            "مثال: [names, info] = fuzzyhelp('zero', 3)",
            (-1, 2), "ابزار توسعه"),
    }
