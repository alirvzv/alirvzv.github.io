"""Phase 904: suffix array with LCP (suffixarray).

The suffix array is built by prefix doubling: suffixes are sorted
by (rank[i], rank[i+k]) pairs with k doubling each round, giving
O(n log^2 n) with plain sorts.  The LCP array follows from Kasai's
linear algorithm.  With a pattern, its occurrences are located by
binary search over the suffix array and returned in text order.
Indices are 1-based, MATLAB style.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def suffixarray(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "suffixarray یک یا دو ورودی می‌خواهد: "
                "[sa, info] = suffixarray(text, pattern)")
        text = H["text_of"](a[0])
        if text is None or text == "":
            raise EvalError("suffixarray: text رشتهٔ ناتهی است")
        if len(text) > 200000:
            raise EvalError("suffixarray: متن بیش از اندازه بلند است")
        pattern = None
        if len(a) == 2:
            pattern = H["text_of"](a[1])
            if pattern is None or pattern == "":
                raise EvalError(
                    "suffixarray: pattern رشتهٔ ناتهی است")
        n = len(text)
        sa = list(range(n))
        rank = [ord(c) for c in text]
        tmp = [0] * n
        k = 1
        while True:
            sa.sort(key=lambda i: (rank[i],
                                   rank[i + k] if i + k < n else -1))
            tmp[sa[0]] = 0
            for j in range(1, n):
                prev, cur = sa[j - 1], sa[j]
                key_prev = (rank[prev],
                            rank[prev + k] if prev + k < n else -1)
                key_cur = (rank[cur],
                           rank[cur + k] if cur + k < n else -1)
                tmp[cur] = tmp[prev] + (key_cur > key_prev)
            rank = tmp[:]
            if rank[sa[-1]] == n - 1:
                break
            k *= 2
        # Kasai: lcp[j] = longest common prefix of suffixes
        # sa[j] and sa[j-1]; lcp[0] = 0.
        pos = [0] * n
        for j, i in enumerate(sa):
            pos[i] = j
        lcp = [0] * n
        h = 0
        for i in range(n):
            j = pos[i]
            if j == 0:
                continue
            other = sa[j - 1]
            while i + h < n and other + h < n \
                    and text[i + h] == text[other + h]:
                h += 1
            lcp[j] = h
            if h:
                h -= 1
        occurrences = []
        if pattern is not None:
            m = len(pattern)
            lo, hi = 0, n
            while lo < hi:
                mid = (lo + hi) // 2
                if text[sa[mid]:sa[mid] + m] < pattern:
                    lo = mid + 1
                else:
                    hi = mid
            first = lo
            lo, hi = first, n
            while lo < hi:
                mid = (lo + hi) // 2
                if text[sa[mid]:sa[mid] + m] <= pattern:
                    lo = mid + 1
                else:
                    hi = mid
            occurrences = sorted(sa[j] + 1
                                 for j in range(first, lo))
        fields = ["lcp", "occurrences", "nOccurrences", "n",
                  "longestRepeat"]
        row = {
            "lcp": np.array([[float(v) for v in lcp]]),
            "occurrences": np.array(
                [[float(v) for v in occurrences]], dtype=float)
            if occurrences else np.zeros((1, 0)),
            "nOccurrences": num(len(occurrences)),
            "n": num(n),
            "longestRepeat": num(max(lcp)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [np.array([[float(i + 1) for i in sa]]), info])

    return {
        "suffixarray": (
            suffixarray,
            "[sa, info] = suffixarray(text, pattern)\n"
            "آرایهٔ پسوندی متن با روش دوبرابرکردن پیشوند و آرایهٔ "
            "LCP با الگوریتم خطی کاسای؛ اندیس‌ها یک‌مبنا هستند. با "
            "pattern، رخدادهای آن با جست‌وجوی دودویی روی آرایهٔ "
            "پسوندی یافته و به ترتیب متن برگردانده می‌شوند و "
            "longestRepeat طول بلندترین زیررشتهٔ تکراری است.\n"
            "مثال: [sa, info] = suffixarray('banana', 'ana')",
            (-1, 2), "دادهٔ بزرگ و سامانه"),
    }
