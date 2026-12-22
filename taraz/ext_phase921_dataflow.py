"""Phase 921: generic dataflow analysis (dataflow).

One fixpoint engine for the classic bit-vector frameworks.
succ is the CFG adjacency matrix (succ(i,j)=1: edge i -> j);
gen and kill are 0/1 matrices with one row per block and one
column per fact.  direction 'forward' (reaching definitions:
IN = meet of predecessor OUTs, OUT = gen | (IN & ~kill)) or
'backward' (live variables: OUT = meet of successor INs,
IN = gen | (OUT & ~kill)); meet 'union' (may) or 'intersection'
(must, initialised to all-ones except the boundary block).
Iteration is chaotic with a hard cap; the round count is
reported.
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
            raise EvalError(f"dataflow: {name} ماتریس عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"dataflow: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.size == 0:
            raise EvalError(f"dataflow: {name} ماتریس ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"dataflow: {name} متناهی است")
        return arr

    def bits(arr, name):
        if not np.all((arr == 0) | (arr == 1)):
            raise EvalError(f"dataflow: {name} فقط ۰ و ۱ دارد")
        return arr.astype(bool)

    def dataflow(it, a):
        if not 3 <= len(a) <= 5:
            raise EvalError(
                "dataflow سه تا پنج ورودی می‌خواهد: [rounds, info] = "
                "dataflow(succ, gen, kill, direction, meet)")
        succ = bits(matrix(a[0], "succ"), "succ")
        gen = bits(matrix(a[1], "gen"), "gen")
        kill = bits(matrix(a[2], "kill"), "kill")
        n = succ.shape[0]
        if succ.shape[1] != n:
            raise EvalError("dataflow: succ مربعی است (بلوک × بلوک)")
        if n > 500:
            raise EvalError("dataflow: بلوک‌ها بیش از اندازه‌اند")
        if gen.shape[0] != n or kill.shape != gen.shape:
            raise EvalError(
                "dataflow: gen و kill هر دو بلوک × واقعیت‌اند")
        if gen.shape[1] > 5000:
            raise EvalError("dataflow: واقعیت‌ها بیش از اندازه‌اند")
        direction = "forward"
        meet_kind = "union"
        if len(a) >= 4:
            direction = H["text_of"](a[3])
            if direction not in ("forward", "backward"):
                raise EvalError(
                    "dataflow: direction یا forward است یا backward")
        if len(a) >= 5:
            meet_kind = H["text_of"](a[4])
            if meet_kind not in ("union", "intersection"):
                raise EvalError(
                    "dataflow: meet یا union است یا intersection")
        m = gen.shape[1]
        preds = [[i for i in range(n) if succ[i, j]] for j in range(n)]
        succs = [[j for j in range(n) if succ[i, j]] for i in range(n)]
        top = np.ones(m, dtype=bool)
        bottom = np.zeros(m, dtype=bool)
        init = top if meet_kind == "intersection" else bottom
        inn = [init.copy() for _ in range(n)]
        out = [init.copy() for _ in range(n)]
        # Boundary: entry IN (forward) / exit OUT (backward) is
        # bottom for union, and stays the identity element; for
        # intersection the boundary is empty facts, not top.
        if direction == "forward":
            inn[0] = bottom.copy()
        else:
            for i in range(n):
                if not succs[i]:
                    out[i] = bottom.copy()

        def meet(sets):
            if not sets:
                return bottom.copy() if meet_kind == "union" \
                    else top.copy()
            acc = sets[0].copy()
            for s in sets[1:]:
                if meet_kind == "union":
                    acc |= s
                else:
                    acc &= s
            return acc

        rounds = 0
        for _ in range(10000):
            rounds += 1
            changed = False
            order = range(n) if direction == "forward" \
                else range(n - 1, -1, -1)
            for i in order:
                if direction == "forward":
                    new_in = bottom.copy() if i == 0 else meet(
                        [out[p] for p in preds[i]])
                    new_out = gen[i] | (new_in & ~kill[i])
                else:
                    new_out = bottom.copy() if not succs[i] else meet(
                        [inn[s] for s in succs[i]])
                    new_in = gen[i] | (new_out & ~kill[i])
                if not (np.array_equal(new_in, inn[i])
                        and np.array_equal(new_out, out[i])):
                    changed = True
                    inn[i], out[i] = new_in, new_out
            if not changed:
                break
        else:
            raise EvalError("dataflow: نقطهٔ ثابت به سقف تکرار رسید")
        fields = ["in", "out", "rounds", "nBlocks", "nFacts",
                  "direction", "meet"]
        row = {
            "in": np.array(inn, dtype=float),
            "out": np.array(out, dtype=float),
            "rounds": num(rounds),
            "nBlocks": num(n),
            "nFacts": num(m),
            "direction": direction,
            "meet": meet_kind,
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(rounds), info])

    return {
        "dataflow": (
            dataflow,
            "[rounds, info] = dataflow(succ, gen, kill, direction, meet)\n"
            "موتور عمومی تحلیل جریان داده برای چارچوب‌های بردار-"
            "بیتی کلاسیک: succ ماتریس مجاورت گراف جریان کنترل و "
            "gen و kill ماتریس‌های ۰/۱ بلوک × واقعیت‌اند. جهت "
            "forward (تعریف‌های رسنده) یا backward (متغیرهای زنده) "
            "و عمل ملاقات union (ممکن) یا intersection (حتمی) "
            "انتخاب می‌شود و IN و OUT هر بلوک تا نقطهٔ ثابت "
            "تکرار می‌شوند؛ شمار دورها گزارش می‌شود.\n"
            "مثال: [rounds, info] = dataflow([0 1 0;0 0 1;0 0 0], "
            "[1 0;0 1;0 0], [0 0;0 0;0 0])",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
