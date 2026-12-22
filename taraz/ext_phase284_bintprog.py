"""Phase 284: bintprog -- binary integer programming, branch and bound.

[x, fval, exitflag, output] = bintprog(f, A, b, Aeq, beq, x0, opts)
minimizes f' x over x in {0,1}^n subject to A x <= b, Aeq x = beq.
Depth-first branch and bound with LP relaxations (HiGHS via
scipy.optimize.linprog), most-fractional branching, incumbent from
rounding + x0 when feasible.  exitflag 1 = optimal, -2 = infeasible,
0 = node limit reached (best incumbent returned).  output.nodes
counts explored nodes.  opts (struct): MaxNodes.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def _empty(v):
        if isinstance(v, str):
            return False
        a = H["as_array"](v)
        return isinstance(a, np.ndarray) and a.size == 0

    def _matrix(v, what):
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or np.iscomplexobj(a):
            raise EvalError(f"bintprog: {what} ماتریس حقیقی است")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"bintprog: {what} نباید NaN یا Inf داشته باشد")
        return a

    def bintprog(it, a):
        if len(a) < 1:
            raise EvalError(
                "bintprog دست‌کم یک ورودی می‌خواهد: "
                "[x, fval] = bintprog(f, A, b)")
        f = _matrix(a[0], "f")
        if f.size == 0 or min(f.shape) != 1:
            raise EvalError("bintprog: f بردار ناتهی است")
        shape = f.shape
        f = f.ravel()
        n = len(f)
        args = list(a[1:]) + [None] * (7 - len(a))
        A = b = Aeq = beq = None
        if args[0] is not None and not _empty(args[0]):
            A = _matrix(args[0], "A")
            if A.shape[1] != n or args[1] is None or _empty(args[1]):
                raise EvalError(
                    "bintprog: A با n ستون و b متناظر لازم است")
            b = _matrix(args[1], "b").ravel()
            if len(b) != A.shape[0]:
                raise EvalError("bintprog: طول b نمی‌خواند")
        if args[2] is not None and not _empty(args[2]):
            Aeq = _matrix(args[2], "Aeq")
            if Aeq.shape[1] != n or args[3] is None \
                    or _empty(args[3]):
                raise EvalError(
                    "bintprog: Aeq با n ستون و beq متناظر لازم است")
            beq = _matrix(args[3], "beq").ravel()
            if len(beq) != Aeq.shape[0]:
                raise EvalError("bintprog: طول beq نمی‌خواند")
        x0 = None
        if args[4] is not None and not _empty(args[4]):
            x0 = _matrix(args[4], "x0").ravel()
            if len(x0) != n or np.any((x0 != 0) & (x0 != 1)):
                raise EvalError(
                    "bintprog: x0 بردار دودویی به طول n است")
        maxnodes = 100000
        if args[5] is not None and not _empty(args[5]):
            if not isinstance(args[5], StructArray) \
                    or args[5].size != 1:
                raise EvalError("bintprog: opts ساختار است")
            opts = {k.lower(): v
                    for k, v in args[5].data[0][0].items()}
            unknown = set(opts) - {"maxnodes"}
            if unknown:
                raise EvalError(
                    "bintprog: گزینهٔ ناشناخته: "
                    + "، ".join(sorted(unknown))
                    + "؛ گزینه MaxNodes است")
            if "maxnodes" in opts:
                mf = float(H["scalar"](opts["maxnodes"]))
                if mf != int(mf) or mf < 1:
                    raise EvalError(
                        "bintprog: MaxNodes عدد صحیح مثبت است")
                maxnodes = int(mf)

        def feasible(x):
            if A is not None and np.any(A @ x > b + 1e-9):
                return False
            if Aeq is not None \
                    and np.any(np.abs(Aeq @ x - beq) > 1e-9):
                return False
            return True

        from scipy.optimize import linprog
        incumbent = None
        best = math.inf
        if x0 is not None and feasible(x0):
            incumbent, best = x0.copy(), float(f @ x0)

        def relax(lb, ub):
            sol = linprog(f, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq,
                          bounds=list(zip(lb, ub)), method="highs")
            if sol.status == 2:      # infeasible
                return None
            if not sol.success:
                return None
            return sol.x, float(sol.fun)

        # Stack of (lb, ub); depth-first, best-bound child first.
        stack = [(np.zeros(n), np.ones(n))]
        nodes = 0
        exitflag = 1
        while stack:
            if nodes >= maxnodes:
                exitflag = 0
                break
            lb, ub = stack.pop()
            nodes += 1
            got = relax(lb, ub)
            if got is None:
                continue
            xlp, bound = got
            if bound >= best - 1e-10:
                continue
            frac = np.abs(xlp - np.round(xlp))
            j = int(np.argmax(frac))
            if frac[j] <= 1e-9:
                xi = np.round(xlp)
                if feasible(xi) and f @ xi < best:
                    incumbent, best = xi, float(f @ xi)
                continue
            # Rounding heuristic for an early incumbent.
            xr = np.clip(np.round(xlp), lb, ub)
            if feasible(xr) and f @ xr < best:
                incumbent, best = xr.copy(), float(f @ xr)
            for val in (1.0, 0.0):   # push 1 first, explore 0 first
                lb2, ub2 = lb.copy(), ub.copy()
                if val == 0.0:
                    ub2[j] = 0.0
                else:
                    lb2[j] = 1.0
                stack.append((lb2, ub2))
        if incumbent is None:
            if exitflag == 0:
                x_out = np.zeros(n)
                fval = math.inf
            else:
                exitflag = -2
                x_out = np.zeros(n)
                fval = math.inf
        else:
            x_out, fval = incumbent, best
        fields = ["nodes", "algorithm", "message"]
        msgs = {1: "بهینهٔ سراسری یافت شد",
                0: "به MaxNodes رسید؛ بهترین جواب یافت‌شده برگشت",
                -2: "مسئله ناشدنی است"}
        row = {"nodes": np.array([[float(nodes)]]),
               "algorithm": "branch-and-bound (LP relaxation)",
               "message": msgs[exitflag]}
        output = StructArray(fields, [[row]])
        return H["multi_out"](it, [
            x_out.reshape(shape), np.array([[fval]]),
            np.array([[float(exitflag)]]), output])

    return {"bintprog": (
        bintprog,
        "[x, fval, exitflag, output] = bintprog(f, A, b, Aeq, beq, "
        "x0, opts)\n"
        "برنامه‌ریزی عددصحیح دودویی: min f'*x با x در {0,1}^n و "
        "A*x<=b و Aeq*x=beq، با شاخه و کران و آزادسازی LP (HiGHS) و "
        "شاخه‌زنی روی کسری‌ترین متغیر؛ exitflag یک یعنی بهینهٔ "
        "سراسری، ‎-2‎ یعنی ناشدنی و صفر یعنی سقف گره opts.MaxNodes. "
        "x0 نقطهٔ شدنی آغازین اختیاری است.\n"
        "مثال: [x, fval] = bintprog([-3; -2], [2 1], 3);",
        (-1, 4), "گراف و بهینه‌سازی")}
