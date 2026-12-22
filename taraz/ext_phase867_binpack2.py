"""Phase 867: bin packing, heuristics vs exact (binpack2).

binpack (phase 258) is first-fit decreasing alone.  binpack2
runs first-fit decreasing (FFD) and best-fit decreasing (BFD)
side by side, computes two lower bounds -- L1 = ceil(total/cap)
and the Martello-Toth style L2 counting items over half capacity
-- and, for n <= 24, proves the optimum by branch and bound
(items in decreasing order, equal-load bins not retried, pruned
by the L1 bound on the remainder).  optimalBins is -1 when the
instance is too large for the exact proof; the heuristics and
bounds still answer.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def binpack2(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "binpack2 یک یا دو ورودی می‌خواهد: "
                "[nbins, info] = binpack2(sizes, capacity)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("binpack2: sizes بردار عددی است، نه رشته")
        arr = H["as_array"](a[0])
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError("binpack2: sizes مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError("binpack2: sizes بردار ناتهی است")
        sizes = arr.ravel()
        capacity = 1.0
        if len(a) == 2:
            try:
                capacity = float(H["scalar"](a[1]))
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    "binpack2: capacity عدد مثبت است") from None
        if not math.isfinite(capacity) or capacity <= 0:
            raise EvalError("binpack2: capacity عدد مثبت است")
        if sizes.size > 100000:
            raise EvalError("binpack2: اقلام بیش از اندازه‌اند")
        if not np.all(np.isfinite(sizes)) or np.any(sizes <= 0):
            raise EvalError("binpack2: اندازه‌ها متناهی و مثبت‌اند")
        if np.any(sizes > capacity + 1e-9):
            raise EvalError(
                "binpack2: قلمی از ظرفیت سطل بزرگ‌تر است و جا نمی‌شود")
        n = sizes.size
        order = sorted(range(n), key=lambda i: (-sizes[i], i))

        def pack(best_fit):
            loads = []
            assign = [0] * n
            for i in order:
                chosen = -1
                if best_fit:
                    room_left = None
                    for b, load in enumerate(loads):
                        left = capacity - load - sizes[i]
                        if left >= -1e-9 and (
                                room_left is None or left < room_left):
                            room_left = left
                            chosen = b
                else:
                    for b, load in enumerate(loads):
                        if load + sizes[i] <= capacity + 1e-9:
                            chosen = b
                            break
                if chosen == -1:
                    loads.append(float(sizes[i]))
                    assign[i] = len(loads)
                else:
                    loads[chosen] += float(sizes[i])
                    assign[i] = chosen + 1
            return assign, loads

        ffd_assign, ffd_loads = pack(False)
        bfd_assign, bfd_loads = pack(True)
        total = float(sizes.sum())
        lower1 = int(math.ceil(total / capacity - 1e-9))
        big = [s for s in sizes if s > capacity / 2.0]
        small_total = total - sum(big)
        residual = sum(capacity - s for s in big)
        lower2 = len(big) + int(math.ceil(
            max(0.0, small_total - residual) / capacity - 1e-9))
        lower = max(lower1, lower2)
        # Exact branch and bound for modest n.
        optimal = -1
        optimal_assign = [0] * n
        nodes = 0
        if n <= 24:
            best = min(len(ffd_loads), len(bfd_loads))
            best_assign = list(ffd_assign if len(ffd_loads) <= best
                               else bfd_assign)
            sorted_sizes = [float(sizes[i]) for i in order]
            suffix = [0.0] * (n + 1)
            for k in range(n - 1, -1, -1):
                suffix[k] = suffix[k + 1] + sorted_sizes[k]
            cap_nodes = 4000000
            # Stack: (k, loads tuple, assign tuple in sorted order)
            stack = [(0, (), ())]
            while stack:
                k, loads, chosen = stack.pop()
                nodes += 1
                if nodes > cap_nodes:
                    raise EvalError(
                        "binpack2: سقف گره‌های اثبات بهینگی گذشت")
                if k == n:
                    if len(loads) < best:
                        best = len(loads)
                        best_assign = [0] * n
                        for pos, b in enumerate(chosen):
                            best_assign[order[pos]] = b + 1
                    continue
                # L1 bound on the remainder given open bins' room.
                room = sum(capacity - load for load in loads)
                extra = max(0.0, suffix[k] - room)
                if len(loads) + math.ceil(extra / capacity - 1e-9) \
                        >= best:
                    continue
                size = sorted_sizes[k]
                seen = set()
                branches = []
                for b, load in enumerate(loads):
                    if load in seen:
                        continue
                    seen.add(load)
                    if load + size <= capacity + 1e-9:
                        new_loads = list(loads)
                        new_loads[b] += size
                        branches.append((tuple(new_loads),
                                         chosen + (b,)))
                if len(loads) + 1 < best:
                    branches.append((loads + (size,),
                                     chosen + (len(loads),)))
                for new_loads, new_chosen in reversed(branches):
                    stack.append((k + 1, new_loads, new_chosen))
            optimal = best
            optimal_assign = best_assign
        width = max(len(ffd_loads), len(bfd_loads),
                    optimal if optimal > 0 else 0)
        loads_matrix = np.zeros((3, width))
        loads_matrix[0, :len(ffd_loads)] = ffd_loads
        loads_matrix[1, :len(bfd_loads)] = bfd_loads
        if optimal > 0:
            opt_loads = [0.0] * optimal
            for i, b in enumerate(optimal_assign):
                opt_loads[b - 1] += float(sizes[i])
            loads_matrix[2, :optimal] = opt_loads
        fields = ["ffdBins", "bfdBins", "optimalBins", "lowerBound",
                  "lowerBoundL1", "lowerBoundL2", "ffdAssign",
                  "bfdAssign", "optimalAssign", "loads", "nodes",
                  "capacity"]
        row = {
            "ffdBins": num(len(ffd_loads)),
            "bfdBins": num(len(bfd_loads)),
            "optimalBins": num(optimal),
            "lowerBound": num(lower),
            "lowerBoundL1": num(lower1),
            "lowerBoundL2": num(lower2),
            "ffdAssign": np.array([ffd_assign], dtype=float),
            "bfdAssign": np.array([bfd_assign], dtype=float),
            "optimalAssign": np.array([optimal_assign], dtype=float),
            "loads": loads_matrix,
            "nodes": num(nodes),
            "capacity": num(capacity),
        }
        info = StructArray(fields, [[row]])
        headline = optimal if optimal > 0 else min(
            len(ffd_loads), len(bfd_loads))
        return multi_out(it, [num(headline), info])

    return {
        "binpack2": (
            binpack2,
            "[nbins, info] = binpack2(sizes, capacity)\n"
            "بسته‌بندی سطل با دو ابتکاری و اثبات دقیق: نخست‌جاگذاری "
            "کاهشی FFD و بهترین‌جاگذاری کاهشی BFD کنار هم اجرا "
            "می‌شوند، دو کران پایین L1 (سقف مجموع بر ظرفیت) و L2 "
            "(اقلام بزرگ‌تر از نصف ظرفیت) حساب می‌شود و برای حداکثر "
            "۲۴ قلم بهینه با شاخه و کران اثبات می‌شود؛ nbins همان "
            "بهینه است و برای نمونه‌های بزرگ‌تر کمینهٔ دو ابتکاری و "
            "optimalBins برابر ‎-1. info شمار سطل هر روش، کران‌ها، "
            "تخصیص هر قلم به سطل در هر روش و بار سطل‌ها (سطرهای "
            "FFD و BFD و بهینه) را می‌دهد. capacity پیش‌فرض ۱ است.\n"
            "مثال: [nbins, info] = binpack2([5 5 4 4 3 3 3 3], 10)",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
