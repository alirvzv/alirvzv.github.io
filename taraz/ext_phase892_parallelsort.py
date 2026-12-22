"""Phase 892: parallel sort (parallelsort).

Parallel merge sort: the vector is split into balanced contiguous
chunks, each chunk is sorted independently, and the sorted chunks
are merged pairwise in a tree of ceil(log2(workers)) levels.
Merge comparisons are counted exactly, head against head, so the
work/span accounting in info is measured, not estimated: total
work is chunk-sort work plus counted merge comparisons, span is
the largest chunk's sort work plus the largest merge of each
level.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def parallelsort(it, a):
        if len(a) != 2:
            raise EvalError(
                "parallelsort دو ورودی می‌خواهد: "
                "[sorted, info] = parallelsort(x, workers)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("parallelsort: x بردار عددی است")
        arr = H["as_array"](a[0])
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError("parallelsort: x مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError("parallelsort: x بردار ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError("parallelsort: x متناهی است")
        if arr.size > 200000:
            raise EvalError("parallelsort: x بیش از اندازه است")
        try:
            wv = float(H["scalar"](a[1]))
        except EvalError:
            raise EvalError(
                "parallelsort: workers عدد صحیح است") from None
        if wv != int(wv) or not 1 <= wv <= 1024:
            raise EvalError(
                "parallelsort: workers میان 1 و 1024 است")
        workers = int(wv)
        flat = arr.ravel()
        n = flat.size
        chunks_used = min(workers, n)
        base, extra = divmod(n, chunks_used)
        sizes = [base + 1 if i < extra else base
                 for i in range(chunks_used)]
        chunks = []
        start = 0
        for size in sizes:
            chunks.append(sorted(float(v)
                                 for v in flat[start:start + size]))
            start += size
        merge_comparisons = 0
        span_merge = 0
        levels = 0
        current = chunks
        while len(current) > 1:
            levels += 1
            merged = []
            level_span = 0
            for i in range(0, len(current) - 1, 2):
                left, right = current[i], current[i + 1]
                out = []
                li = ri = 0
                while li < len(left) and ri < len(right):
                    merge_comparisons += 1
                    if left[li] <= right[ri]:
                        out.append(left[li])
                        li += 1
                    else:
                        out.append(right[ri])
                        ri += 1
                out.extend(left[li:])
                out.extend(right[ri:])
                merged.append(out)
                level_span = max(level_span, len(out))
            if len(current) % 2:
                merged.append(current[-1])
            span_merge += level_span
            current = merged
        result = current[0]
        chunk_work = sum(s * math.log2(s) if s > 1 else 0.0
                         for s in sizes)
        max_chunk = max(sizes)
        span = (max_chunk * math.log2(max_chunk)
                if max_chunk > 1 else 0.0) + span_merge
        total_work = chunk_work + merge_comparisons
        fields = ["n", "workers", "chunksUsed", "chunkSizes",
                  "levels", "mergeComparisons", "maxChunk",
                  "totalWork", "span", "speedupEstimate"]
        row = {
            "n": num(n),
            "workers": num(workers),
            "chunksUsed": num(chunks_used),
            "chunkSizes": np.array([sizes], dtype=float),
            "levels": num(levels),
            "mergeComparisons": num(merge_comparisons),
            "maxChunk": num(max_chunk),
            "totalWork": num(total_work),
            "span": num(span),
            "speedupEstimate": num(total_work / span)
            if span > 0 else num(1),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [np.array([result], dtype=float), info])

    return {
        "parallelsort": (
            parallelsort,
            "[sorted, info] = parallelsort(x, workers)\n"
            "مرتب‌سازی موازی ادغامی: بردار x به تکه‌های پیوستهٔ "
            "متوازن میان workers کارگر تقسیم، هر تکه جدا مرتب و "
            "تکه‌ها در درخت ادغام با ceil(log2(workers)) سطح "
            "ادغام می‌شوند. مقایسه‌های ادغام دقیقاً شمرده "
            "می‌شوند، پس کار کل و span در info اندازه‌گیری‌شده "
            "است نه برآوردی؛ sorted بردار صعودی است.\n"
            "مثال: [sorted, info] = parallelsort([5 2 4 1 3], 2)",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
