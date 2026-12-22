"""Phase 914: quotient filter (quotientfilter).

An approximate membership filter like a Bloom filter, but built
on quotienting: each key's fingerprint splits into a quotient
(the canonical slot) and a remainder stored in the table.  Runs
of equal quotient sit sorted and contiguous, clusters of runs
pack together, and three metadata bits per slot (is_occupied,
is_continuation, is_shifted) let lookup find a run by scanning
back to the cluster start.  No false negatives; false positives
at rate about 2^-rbits.  Insertion shifts the cluster right.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def int_vector(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(
                f"quotientfilter: {name} بردار عدد صحیح است")
        arr = np.asarray(H["as_array"](value), dtype=float)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(
                    f"quotientfilter: {name} مختلط نیست")
            arr = arr.real
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(
                f"quotientfilter: {name} بردار ناتهی است")
        arr = arr.ravel()
        if not np.all(np.isfinite(arr)) \
                or np.any(arr != np.floor(arr)) \
                or np.any(arr < 0) or np.any(arr > 2 ** 53):
            raise EvalError(
                f"quotientfilter: {name} عددهای صحیح نامنفی است")
        return [int(v) for v in arr]

    def quotientfilter(it, a):
        if not 2 <= len(a) <= 4:
            raise EvalError(
                "quotientfilter دو تا چهار ورودی می‌خواهد: "
                "[found, info] = quotientfilter(keys, queries, "
                "qbits, rbits)")
        keys = int_vector(a[0], "keys")
        queries = int_vector(a[1], "queries")
        if len(keys) > 200000 or len(queries) > 200000:
            raise EvalError(
                "quotientfilter: ورودی بیش از اندازه است")
        qbits, rbits = 10, 8
        if len(a) >= 3:
            raw = int_vector(a[2], "qbits")
            if len(raw) != 1 or not 2 <= raw[0] <= 20:
                raise EvalError(
                    "quotientfilter: qbits میان ۲ تا ۲۰ است")
            qbits = raw[0]
        if len(a) == 4:
            raw = int_vector(a[3], "rbits")
            if len(raw) != 1 or not 1 <= raw[0] <= 32:
                raise EvalError(
                    "quotientfilter: rbits میان ۱ تا ۳۲ است")
            rbits = raw[0]
        n = 1 << qbits
        if len(set(keys)) >= n:
            raise EvalError(
                "quotientfilter: کلیدها از خانه‌های پالایه "
                "(۲^qbits) کمترند؛ qbits را بزرگ‌تر کنید")
        rem = [None] * n
        occ = [False] * n
        cont = [False] * n
        shift = [False] * n

        def fingerprint(key):
            h = (key * 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
            h >>= 64 - (qbits + rbits)
            return h >> rbits, h & ((1 << rbits) - 1)

        def find_run(fq):
            if not occ[fq]:
                return None
            b = fq
            while shift[b]:
                b = (b - 1) % n
            s = b
            while b != fq:
                while True:
                    s = (s + 1) % n
                    if not cont[s]:
                        break
                while True:
                    b = (b + 1) % n
                    if occ[b]:
                        break
            return s

        def lookup(key):
            fq, fr = fingerprint(key)
            s = find_run(fq)
            if s is None:
                return False
            while True:
                if rem[s] == fr:
                    return True
                s = (s + 1) % n
                if not cont[s]:
                    return False

        inserted = 0
        for key in keys:
            fq, fr = fingerprint(key)
            if lookup(key):
                continue
            if occ[fq]:
                s = find_run(fq)
                start = s
                while True:
                    if rem[s] > fr:
                        break
                    nxt = (s + 1) % n
                    if not cont[nxt]:
                        s = nxt
                        break
                    s = nxt
                new_cont = s != start
                make_cont = s == start
            else:
                occ[fq] = True
                s = find_run(fq)
                new_cont = False
                make_cont = False
            cur_rem, cur_cont = fr, new_cont
            cur_shift = s != fq
            slot = s
            first = True
            while True:
                if rem[slot] is None:
                    rem[slot] = cur_rem
                    cont[slot] = cur_cont
                    shift[slot] = cur_shift
                    break
                old_rem, old_cont = rem[slot], cont[slot]
                if first and make_cont:
                    old_cont = True
                rem[slot] = cur_rem
                cont[slot] = cur_cont
                shift[slot] = cur_shift
                cur_rem, cur_cont = old_rem, old_cont
                cur_shift = True
                slot = (slot + 1) % n
                first = False
            inserted += 1
        found = [1.0 if lookup(q) else 0.0 for q in queries]
        fields = ["remainders", "occupied", "continuation",
                  "shifted", "capacity", "loadFactor",
                  "falsePositiveRate", "nInserted", "nDuplicates"]
        row = {
            "remainders": np.array(
                [[float(v) if v is not None else np.nan
                  for v in rem]]),
            "occupied": np.array(
                [[1.0 if v else 0.0 for v in occ]]),
            "continuation": np.array(
                [[1.0 if v else 0.0 for v in cont]]),
            "shifted": np.array(
                [[1.0 if v else 0.0 for v in shift]]),
            "capacity": num(n),
            "loadFactor": num(inserted / n),
            "falsePositiveRate": num(2.0 ** -rbits),
            "nInserted": num(inserted),
            "nDuplicates": num(len(keys) - inserted),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [np.array([found], dtype=float), info])

    return {
        "quotientfilter": (
            quotientfilter,
            "[found, info] = quotientfilter(keys, queries, qbits, "
            "rbits)\n"
            "پالایهٔ خارج‌قسمتی: پالایهٔ عضویت تقریبی بر پایهٔ "
            "خارج‌قسمت‌گیری؛ اثر انگشت هر کلید به خارج‌قسمت (خانهٔ "
            "متعارف) و باقی‌ماندهٔ ذخیره‌شده می‌شکند، اجراهای هم‌"
            "خارج‌قسمت مرتب و پیوسته می‌نشینند و سه بیت فرادادهٔ هر "
            "خانه (occupied و continuation و shifted) جست‌وجو را با "
            "بازگشت تا آغاز خوشه ممکن می‌کند. منفی کاذب هرگز نیست و "
            "نرخ مثبت کاذب نزدیک ۲^-rbits است؛ qbits لگاریتم شمار "
            "خانه‌هاست. info باقی‌مانده‌ها و هر سه بیت را دارد.\n"
            "مثال: [found, info] = quotientfilter([10 20 30 40], "
            "[20 25 40], 6, 8)",
            (-1, 2), "دادهٔ بزرگ و سامانه"),
    }
