"""Phase 923: register allocation by graph coloring (regalloc).

Chaitin simplify/select: repeatedly remove a node whose degree
(in the remaining graph) is below K; when none exists, spill
the highest-degree node (ties: lowest index) and remove it.
Selection then walks the removal order backwards, giving each
node the lowest register none of its already-colored neighbours
holds; spilled nodes get 0.  The interference matrix must be
symmetric with a zero diagonal.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def regalloc(it, a):
        if len(a) != 2:
            raise EvalError(
                "regalloc دو ورودی می‌خواهد: "
                "[colors, info] = regalloc(interference, K)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("regalloc: interference ماتریس عددی است")
        arr = H["as_array"](a[0])
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError("regalloc: interference مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1] \
                or arr.size == 0:
            raise EvalError(
                "regalloc: interference ماتریس مربعی ناتهی است")
        n = arr.shape[0]
        if n > 2000:
            raise EvalError("regalloc: گره‌ها بیش از اندازه‌اند")
        if not np.all(np.isfinite(arr)) \
                or not np.all((arr == 0) | (arr == 1)):
            raise EvalError("regalloc: interference فقط ۰ و ۱ دارد")
        if np.any(np.diag(arr) != 0):
            raise EvalError(
                "regalloc: قطر interference صفر است "
                "(گره با خودش تداخل ندارد)")
        if not np.array_equal(arr, arr.T):
            raise EvalError("regalloc: interference متقارن است")
        karr = H["as_array"](a[1])
        if karr.size != 1 or float(karr.ravel()[0]) != int(
                float(karr.ravel()[0])):
            raise EvalError("regalloc: K عدد صحیح است")
        K = int(float(karr.ravel()[0]))
        if not 1 <= K <= 1024:
            raise EvalError("regalloc: K میان ۱ و ۱۰۲۴ است")
        neighbours = [set(np.nonzero(arr[i])[0].tolist())
                      for i in range(n)]
        remaining = set(range(n))
        order = []          # removal order
        spilled = []
        while remaining:
            degree = {v: len(neighbours[v] & remaining)
                      for v in remaining}
            simple = [v for v in remaining if degree[v] < K]
            if simple:
                pick = min(simple, key=lambda v: (degree[v], v))
            else:
                pick = min(remaining, key=lambda v: (-degree[v], v))
                spilled.append(pick)
            remaining.remove(pick)
            order.append(pick)
        colors = [0] * n
        spill_set = set(spilled)
        for v in reversed(order):
            if v in spill_set:
                colors[v] = 0
                continue
            used = {colors[u] for u in neighbours[v] if colors[u] > 0}
            free = [c for c in range(1, K + 1) if c not in used]
            if not free:
                # Cannot happen for simplified nodes (degree < K at
                # removal), but never emit an invalid coloring.
                raise EvalError(
                    "regalloc: رنگ‌آمیزی داخلی نامعتبر شد")
            colors[v] = free[0]
        fields = ["colors", "spilled", "order", "nSpills",
                  "nRegisters", "K", "n"]
        row = {
            "colors": np.array([colors], dtype=float),
            "spilled": np.array(
                [[s + 1 for s in sorted(spilled)]], dtype=float)
                if spilled else np.zeros((1, 0)),
            "order": np.array([[v + 1 for v in order]], dtype=float),
            "nSpills": num(len(spilled)),
            "nRegisters": num(max(colors) if colors else 0),
            "K": num(K),
            "n": num(n),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [np.array([colors], dtype=float), info])

    return {
        "regalloc": (
            regalloc,
            "[colors, info] = regalloc(interference, K)\n"
            "تخصیص ثبات با رنگ‌آمیزی گراف به روش چیتین: در فاز "
            "ساده‌سازی گرهٔ با درجهٔ کمتر از K برداشته می‌شود و "
            "اگر هیچ گرهی چنین نباشد پردرجه‌ترین گره سرریز "
            "(spill) می‌شود؛ در فاز انتخاب، وارون ترتیب برداشت، "
            "کمترین ثبات آزادِ همسایه‌ها داده می‌شود و گرهٔ "
            "سرریز رنگ صفر می‌گیرد. ماتریس تداخل متقارن و قطرش "
            "صفر است.\n"
            "مثال: [colors, info] = regalloc([0 1 0;1 0 1;0 1 0], 2)",
            (2, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
