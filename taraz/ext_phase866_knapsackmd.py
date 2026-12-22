"""Phase 866: multidimensional and multiple knapsack, exact.

knapsackmd: values (n), weights (n x d), capacities (d).  Exact
branch and bound; the node bound is the minimum over dimensions
of the fractional-knapsack bound in that dimension alone (a valid
relaxation of the multidimensional problem).  Items are branched
in decreasing value density against the tightest dimension.

multiknapsack: values (n), weights (n), capacities (m bins).
Exact branch and bound assigning each item to a bin or to none;
bound is the fractional knapsack over total remaining capacity,
and bins with equal load are not retried (symmetry breaking).

Both report the node count and a zero gap: the answer is proven
optimal, not a heuristic incumbent.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vector(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"{name}: بردار عددی است، نه رشته")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"{name}: ورودی مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(f"{name}: بردار ناتهی است")
        arr = arr.ravel()
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"{name}: همهٔ خانه‌ها متناهی‌اند")
        return arr

    def matrix(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"{name}: ماتریس عددی است، نه رشته")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"{name}: ورودی مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.size == 0:
            raise EvalError(f"{name}: ماتریس ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"{name}: همهٔ خانه‌ها متناهی‌اند")
        return arr

    def fractional_bound(order, start, values, weights, capacity):
        """Fractional knapsack value of items order[start:] in 1-D."""
        total = 0.0
        room = capacity
        for idx in order[start:]:
            w = weights[idx]
            if w <= room:
                total += values[idx]
                room -= w
            elif w > 0:
                total += values[idx] * room / w
                break
        return total

    def knapsackmd(it, a):
        if len(a) != 3:
            raise EvalError(
                "knapsackmd سه ورودی می‌خواهد: [best, info] = "
                "knapsackmd(values, weights, capacities)")
        values = vector(a[0], "knapsackmd: values")
        weights = matrix(a[1], "knapsackmd: weights")
        capacities = vector(a[2], "knapsackmd: capacities")
        n, d = weights.shape
        if values.size != n or capacities.size != d:
            raise EvalError(
                "knapsackmd: اگر weights اندازهٔ n×d است، values "
                "طول n و capacities طول d دارد")
        if n > 60 or d > 20:
            raise EvalError("knapsackmd: مسئله بیش از اندازه بزرگ است")
        if np.any(values < 0) or np.any(weights < 0) \
                or np.any(capacities < 0):
            raise EvalError(
                "knapsackmd: ارزش، وزن و ظرفیت نامنفی‌اند")
        # Density against the tightest dimension orders branching.
        scale = np.where(capacities > 0, capacities, 1.0)
        density = values / np.maximum(
            (weights / scale[None, :]).max(axis=1), 1e-12)
        order = sorted(range(n), key=lambda i: (-density[i], i))
        # Per-dimension fractional orderings for the bound.
        dim_order = []
        for k in range(d):
            dim_order.append(sorted(
                range(n),
                key=lambda i, k=k: (
                    -(values[i] / weights[i, k])
                    if weights[i, k] > 0 else -math.inf, i)))
        pos_in_order = {item: p for p, item in enumerate(order)}

        def bound(start, current, loads):
            # Items not yet branched are order[start:]; in each
            # dimension take them in that dimension's density order.
            remaining = set(order[start:])
            best_extra = math.inf
            for k in range(d):
                room = capacities[k] - loads[k]
                extra = 0.0
                for idx in dim_order[k]:
                    if idx not in remaining:
                        continue
                    w = weights[idx, k]
                    if w <= room:
                        extra += values[idx]
                        room -= w
                    elif w > 0:
                        extra += values[idx] * room / w
                        break
                best_extra = min(best_extra, extra)
            return current + best_extra

        best_value = 0.0
        best_sel = [0] * n
        nodes = 0
        cap_nodes = 4000000
        # Stack entries: (start, current, loads tuple, chosen tuple)
        stack = [(0, 0.0, tuple([0.0] * d), ())]
        while stack:
            start, current, loads, chosen = stack.pop()
            nodes += 1
            if nodes > cap_nodes:
                raise EvalError(
                    "knapsackmd: سقف گره‌های شاخه و کران گذشت")
            if current > best_value:
                best_value = current
                best_sel = [0] * n
                for item in chosen:
                    best_sel[item] = 1
            if start >= n:
                continue
            if bound(start, current, loads) <= best_value + 1e-9:
                continue
            item = order[start]
            # Exclude branch first so include is explored first.
            stack.append((start + 1, current, loads, chosen))
            new_loads = tuple(loads[k] + weights[item, k]
                              for k in range(d))
            if all(new_loads[k] <= capacities[k] + 1e-9
                   for k in range(d)):
                stack.append((start + 1, current + values[item],
                              new_loads, chosen + (item,)))
        loads = weights.T @ np.array(best_sel, dtype=float)
        fields = ["selection", "loads", "nodes", "gap", "nItems",
                  "nDims"]
        row = {
            "selection": np.array([best_sel], dtype=float),
            "loads": np.array([loads]),
            "nodes": num(nodes),
            "gap": num(0),
            "nItems": num(n),
            "nDims": num(d),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(best_value), info])

    def multiknapsack(it, a):
        if len(a) != 3:
            raise EvalError(
                "multiknapsack سه ورودی می‌خواهد: [best, info] = "
                "multiknapsack(values, weights, capacities)")
        values = vector(a[0], "multiknapsack: values")
        weights = vector(a[1], "multiknapsack: weights")
        capacities = vector(a[2], "multiknapsack: capacities")
        n = values.size
        m = capacities.size
        if weights.size != n:
            raise EvalError(
                "multiknapsack: values و weights هم‌طول‌اند")
        if n > 30 or m > 8:
            raise EvalError(
                "multiknapsack: مسئله بیش از اندازه بزرگ است")
        if np.any(values < 0) or np.any(weights < 0) \
                or np.any(capacities < 0):
            raise EvalError(
                "multiknapsack: ارزش، وزن و ظرفیت نامنفی‌اند")
        order = sorted(range(n),
                       key=lambda i: (-(values[i] / weights[i])
                                      if weights[i] > 0
                                      else -math.inf, i))
        best_value = 0.0
        best_assign = [0] * n
        nodes = 0
        cap_nodes = 4000000
        # Stack: (start, current, loads tuple, assign dict tuple)
        stack = [(0, 0.0, tuple([0.0] * m), ())]
        while stack:
            start, current, loads, chosen = stack.pop()
            nodes += 1
            if nodes > cap_nodes:
                raise EvalError(
                    "multiknapsack: سقف گره‌های شاخه و کران گذشت")
            if current > best_value:
                best_value = current
                best_assign = [0] * n
                for item, b in chosen:
                    best_assign[item] = b + 1
            if start >= n:
                continue
            room = float(capacities.sum() - sum(loads))
            extra = fractional_bound(
                order, start, values, weights, room)
            if current + extra <= best_value + 1e-9:
                continue
            item = order[start]
            # Skip branch first, then bins (explored in reverse).
            stack.append((start + 1, current, loads, chosen))
            seen_bins = set()
            for b in range(m - 1, -1, -1):
                key = (loads[b], capacities[b])
                if key in seen_bins:
                    continue        # symmetric bins only
                seen_bins.add(key)
                if loads[b] + weights[item] <= capacities[b] + 1e-9:
                    new_loads = list(loads)
                    new_loads[b] += weights[item]
                    stack.append((start + 1,
                                  current + values[item],
                                  tuple(new_loads),
                                  chosen + ((item, b),)))
        loads = np.zeros(m)
        bin_values = np.zeros(m)
        for i, b in enumerate(best_assign):
            if b:
                loads[b - 1] += weights[i]
                bin_values[b - 1] += values[i]
        fields = ["assignment", "loads", "binValues", "nodes",
                  "gap", "nItems", "nBins"]
        row = {
            "assignment": np.array([best_assign], dtype=float),
            "loads": np.array([loads]),
            "binValues": np.array([bin_values]),
            "nodes": num(nodes),
            "gap": num(0),
            "nItems": num(n),
            "nBins": num(m),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(best_value), info])

    return {
        "knapsackmd": (
            knapsackmd,
            "[best, info] = knapsackmd(values, weights, capacities)\n"
            "کوله‌پشتی چندبعدی دقیق با شاخه و کران: weights ماتریس "
            "اقلام×ابعاد و capacities ظرفیت هر بعد است. کران هر گره "
            "کمینهٔ کران کسری تک‌بعدی روی همهٔ ابعاد است، پس best "
            "بهینهٔ اثبات‌شده است نه حدس. info گزینش صفر و یک اقلام "
            "به ترتیب ورودی، بار هر بعد، شمار گره‌های کاویده و شکاف "
            "صفر را می‌دهد. حداکثر ۶۰ قلم و ۲۰ بعد.\n"
            "مثال: [best, info] = knapsackmd([10 9 8], "
            "[4 4; 4 3; 3 4], [7 7])",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
        "multiknapsack": (
            multiknapsack,
            "[best, info] = multiknapsack(values, weights, "
            "capacities)\n"
            "کوله‌پشتی چندگانهٔ دقیق با شاخه و کران: هر قلم به یکی "
            "از سطل‌هایی با ظرفیت‌های capacities می‌رود یا کنار "
            "گذاشته می‌شود. کران گره کولهٔ کسری روی مجموع ظرفیت "
            "باقی‌مانده است و سطل‌های هم‌بار دوباره آزموده نمی‌شوند؛ "
            "best بهینهٔ اثبات‌شده است. info تخصیص هر قلم (صفر یعنی "
            "کنارگذاشته)، بار و ارزش هر سطل و شمار گره‌ها را می‌دهد. "
            "حداکثر ۳۰ قلم و ۸ سطل.\n"
            "مثال: [best, info] = multiknapsack([10 9 8 7], "
            "[5 4 3 3], [7 6])",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
