"""Phase 922: SSA construction (ssabuild).

Cytron et al.: dominators by iterative bit-vector intersection,
immediate dominators from the dominator sets, dominance
frontiers by the runner algorithm, and iterated-DF phi
placement for every variable defined in the given defs matrix
(blocks x variables, 0/1).  Unreachable blocks get idom 0 and
no phis.  Outputs: phi matrix, idom vector, dominator matrix,
dominance-frontier matrix and the phi count.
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
            raise EvalError(f"ssabuild: {name} ماتریس عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"ssabuild: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.size == 0:
            raise EvalError(f"ssabuild: {name} ماتریس ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"ssabuild: {name} متناهی است")
        if not np.all((arr == 0) | (arr == 1)):
            raise EvalError(f"ssabuild: {name} فقط ۰ و ۱ دارد")
        return arr.astype(bool)

    def ssabuild(it, a):
        if len(a) != 2:
            raise EvalError(
                "ssabuild دو ورودی می‌خواهد: "
                "[nPhi, info] = ssabuild(succ, defs)")
        succ = matrix(a[0], "succ")
        defs = matrix(a[1], "defs")
        n = succ.shape[0]
        if succ.shape[1] != n:
            raise EvalError("ssabuild: succ مربعی است (بلوک × بلوک)")
        if n > 500:
            raise EvalError("ssabuild: بلوک‌ها بیش از اندازه‌اند")
        if defs.shape[0] != n:
            raise EvalError(
                "ssabuild: defs یک سطر به ازای هر بلوک دارد")
        if defs.shape[1] > 1000:
            raise EvalError("ssabuild: متغیرها بیش از اندازه‌اند")
        preds = [[i for i in range(n) if succ[i, j]] for j in range(n)]
        succs = [[j for j in range(n) if succ[i, j]] for i in range(n)]
        # Reachability from entry block 1 (index 0).
        reachable = [False] * n
        stack = [0]
        reachable[0] = True
        while stack:
            u = stack.pop()
            for v in succs[u]:
                if not reachable[v]:
                    reachable[v] = True
                    stack.append(v)
        # Dominators: dom(entry)={entry}; dom(b) = {b} u meet preds.
        dom = [set(range(n)) if reachable[i] else set()
               for i in range(n)]
        dom[0] = {0}
        for _ in range(10000):
            changed = False
            for b in range(1, n):
                if not reachable[b]:
                    continue
                rp = [p for p in preds[b] if reachable[p]]
                if not rp:
                    new = {b}
                else:
                    new = set(dom[rp[0]])
                    for p in rp[1:]:
                        new &= dom[p]
                    new.add(b)
                if new != dom[b]:
                    dom[b] = new
                    changed = True
            if not changed:
                break
        else:
            raise EvalError("ssabuild: سلطه‌گرها به سقف تکرار رسیدند")
        # Immediate dominator: strict dominator with largest dom set.
        idom = [0] * n
        for b in range(1, n):
            if not reachable[b]:
                continue
            strict = dom[b] - {b}
            idom[b] = max(strict, key=lambda d: len(dom[d])) + 1 \
                if strict else 0
        # Dominance frontiers (runner algorithm).
        df = [set() for _ in range(n)]
        for b in range(n):
            if not reachable[b]:
                continue
            rp = [p for p in preds[b] if reachable[p]]
            if len(rp) < 2:
                continue
            for p in rp:
                runner = p
                for _ in range(n + 1):
                    if idom[b] == runner + 1:
                        break
                    df[runner].add(b)
                    if runner == 0:
                        break
                    runner = idom[runner] - 1
                    if runner < 0:
                        break
        # Iterated dominance frontier phi placement per variable.
        nvars = defs.shape[1]
        phi = np.zeros((n, nvars))
        for v in range(nvars):
            work = [b for b in range(n)
                    if defs[b, v] and reachable[b]]
            has_phi = [False] * n
            ever = [False] * n
            for b in work:
                ever[b] = True
            while work:
                b = work.pop()
                for y in df[b]:
                    if not has_phi[y]:
                        has_phi[y] = True
                        phi[y, v] = 1
                        if not ever[y]:
                            ever[y] = True
                            work.append(y)
        dom_mat = np.zeros((n, n))
        for b in range(n):
            for d in dom[b]:
                dom_mat[b, d] = 1
        df_mat = np.zeros((n, n))
        for b in range(n):
            for y in df[b]:
                df_mat[b, y] = 1
        fields = ["phi", "idom", "dom", "df", "nPhi", "nBlocks",
                  "nVars", "reachable"]
        row = {
            "phi": phi,
            "idom": np.array([idom], dtype=float),
            "dom": dom_mat,
            "df": df_mat,
            "nPhi": num(int(phi.sum())),
            "nBlocks": num(n),
            "nVars": num(nvars),
            "reachable": np.array(
                [[1.0 if r else 0.0 for r in reachable]]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(int(phi.sum())), info])

    return {
        "ssabuild": (
            ssabuild,
            "[nPhi, info] = ssabuild(succ, defs)\n"
            "ساخت صورت SSA به روش سایترون: سلطه‌گرها با اشتراک "
            "تکراری، سلطه‌گر بلافصل هر بلوک، مرز سلطه با الگوریتم "
            "دونده و جای‌گذاری تابع فی در مرز سلطهٔ تکرارشونده "
            "برای هر متغیرِ ماتریس defs (بلوک × متغیر). بلوک "
            "دست‌نیافتنی سلطه‌گر بلافصل صفر و فی ندارد. ماتریس فی، "
            "بردار idom و ماتریس‌های سلطه و مرز سلطه برمی‌گردد.\n"
            "مثال: [nPhi, info] = ssabuild("
            "[0 1 1 0;0 0 0 1;0 0 0 1;0 0 0 0], [0;1;1;0])",
            (2, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
