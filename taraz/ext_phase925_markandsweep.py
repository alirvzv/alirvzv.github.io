"""Phase 925: mark-and-sweep garbage collection (markandsweep).

heap(i,j)=1 means object i references object j.  Marking walks
from the root set (1-based indices); everything unreached --
including unreachable cycles, which reference counting would
leak -- is swept.  With a sizes vector, live/freed bytes and
the forwarding addresses of a compacting pass are reported:
live objects keep their relative order and are packed from
address 0; dead objects get address -1.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def matrix(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"markandsweep: {name} عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"markandsweep: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2:
            raise EvalError(f"markandsweep: {name} ماتریس است")
        if arr.size and not np.all(np.isfinite(arr)):
            raise EvalError(f"markandsweep: {name} متناهی است")
        return arr

    def markandsweep(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "markandsweep دو یا سه ورودی می‌خواهد: [live, info] = "
                "markandsweep(heap, roots, sizes)")
        heap = matrix(a[0], "heap")
        n = heap.shape[0]
        if heap.shape[1] != n or n == 0:
            raise EvalError(
                "markandsweep: heap ماتریس مربعی ناتهی است")
        if n > 5000:
            raise EvalError("markandsweep: اشیا بیش از اندازه‌اند")
        if not np.all((heap == 0) | (heap == 1)):
            raise EvalError("markandsweep: heap فقط ۰ و ۱ دارد")
        roots_arr = matrix(a[1], "roots")
        if roots_arr.size and min(roots_arr.shape) != 1:
            raise EvalError("markandsweep: roots بردار است")
        roots = []
        for v in roots_arr.ravel():
            if v != int(v) or not 1 <= v <= n:
                raise EvalError(
                    "markandsweep: ریشه‌ها شاخص یک‌مبنای اشیا هستند")
            if int(v) - 1 not in roots:
                roots.append(int(v) - 1)
        sizes = np.ones(n)
        if len(a) == 3:
            s = matrix(a[2], "sizes")
            if min(s.shape) != 1 or s.size != n:
                raise EvalError(
                    "markandsweep: sizes برداری هم‌طول اشیاست")
            sizes = s.ravel()
            if np.any(sizes < 0):
                raise EvalError("markandsweep: اندازه‌ها نامنفی‌اند")
        # Mark: iterative DFS from the roots.
        live = [False] * n
        stack = list(roots)
        for r in roots:
            live[r] = True
        marked = 0
        while stack:
            u = stack.pop()
            marked += 1
            if marked > n:
                raise EvalError(
                    "markandsweep: نشانه‌گذاری به سقف رسید")
            for v in np.nonzero(heap[u])[0]:
                if not live[v]:
                    live[v] = True
                    stack.append(int(v))
        # Sweep + compaction addresses.
        addresses = [-1.0] * n
        cursor = 0.0
        for i in range(n):
            if live[i]:
                addresses[i] = cursor
                cursor += sizes[i]
        live_mask = np.array([[1.0 if x else 0.0 for x in live]])
        freed = [i + 1 for i in range(n) if not live[i]]
        fields = ["live", "freed", "addresses", "nLive", "nFreed",
                  "liveBytes", "freedBytes", "nRoots", "n"]
        row = {
            "live": live_mask,
            "freed": np.array([freed], dtype=float) if freed
                     else np.zeros((1, 0)),
            "addresses": np.array([addresses]),
            "nLive": num(sum(live)),
            "nFreed": num(len(freed)),
            "liveBytes": num(float(sum(
                sizes[i] for i in range(n) if live[i]))),
            "freedBytes": num(float(sum(
                sizes[i] for i in range(n) if not live[i]))),
            "nRoots": num(len(roots)),
            "n": num(n),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [live_mask, info])

    return {
        "markandsweep": (
            markandsweep,
            "[live, info] = markandsweep(heap, roots, sizes)\n"
            "زباله‌روب نشانه-جارو: heap(i,j)=1 یعنی شیء i به j "
            "ارجاع می‌دهد؛ نشانه‌گذاری از مجموعهٔ ریشه‌ها "
            "(شاخص یک‌مبنا) راه می‌افتد و هرچه دست‌نیافتنی بماند "
            "جارو می‌شود، از جمله چرخهٔ دست‌نیافتنی که شمارش "
            "ارجاع نشتش می‌دهد. با بردار sizes بایت‌های زنده و "
            "آزادشده و نشانی‌های فشرده‌سازی (ترتیب نسبی زنده‌ها "
            "حفظ و از صفر چیده می‌شوند؛ مرده ‎-1‎) برمی‌گردد.\n"
            "مثال: [live, info] = markandsweep("
            "[0 1 0 0;0 0 1 0;0 1 0 0;0 0 0 1], 1, [10 20 30 40])",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
