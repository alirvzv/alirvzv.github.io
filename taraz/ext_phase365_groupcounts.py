"""Phase 365: group counts, 2-D histogram, pivot table.

discretize/groupsummary exist (194/core); this adds groupcounts,
histcounts2 and pivot (row x column aggregation of values).
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    CellArray = H["CellArray"]

    def labels(a, name, what):
        """Return (list of hashable labels, is_text)."""
        if isinstance(a, CellArray):
            vals = [c for row in a.data for c in row]
            if not vals or any(H["text_of"](v) is None for v in vals):
                raise EvalError(f"{name}: {what} سلولی باید رشته باشد")
            return [H["text_of"](v) for v in vals], True
        if isinstance(a, H["StringArray"]):
            vals = [c for row in a.data for c in row]
            if not vals or any(v is None for v in vals):
                raise EvalError(f"{name}: {what} نباید تهی یا missing باشد")
            return vals, True
        try:
            x = np.asarray(H["as_array"](a), dtype=float)
        except Exception:
            raise EvalError(f"{name}: {what} باید بردار عددی یا "
                            "سلول رشته‌ای باشد") from None
        if x.ndim != 2 or min(x.shape) != 1 or x.size == 0:
            raise EvalError(f"{name}: {what} باید بردار ناتهی باشد")
        return [float(v) for v in x.ravel()], False

    def numeric_vec(a, name, what):
        try:
            x = np.asarray(H["as_array"](a), dtype=float)
        except Exception:
            raise EvalError(f"{name}: {what} باید بردار عددی باشد") \
                from None
        if x.ndim != 2 or min(x.shape) != 1 or x.size == 0:
            raise EvalError(f"{name}: {what} باید بردار ناتهی باشد")
        return x.ravel()

    def uniq_sorted(vals):
        seen = []
        for v in vals:
            if isinstance(v, float) and math.isnan(v):
                if not any(isinstance(s, float) and math.isnan(s)
                           for s in seen):
                    seen.append(v)
            elif v not in seen:
                seen.append(v)
        return sorted(seen, key=lambda v: (isinstance(v, float)
                                           and math.isnan(v), v))

    def key(v):
        return "NaN" if isinstance(v, float) and math.isnan(v) else v

    def wrap_labels(vals, is_text):
        if is_text:
            return CellArray([[v] for v in vals])
        return np.array(vals, dtype=float).reshape(-1, 1)

    def groupcounts(it, a):
        if len(a) != 1:
            raise EvalError("groupcounts یک ورودی می‌خواهد: "
                            "[counts, groups] = groupcounts(x)")
        vals, is_text = labels(a[0], "groupcounts", "x")
        groups = uniq_sorted(vals)
        tally = {key(g): 0 for g in groups}
        for v in vals:
            tally[key(v)] += 1
        counts = np.array([tally[key(g)] for g in groups],
                          dtype=float).reshape(-1, 1)
        return multi_out(it, [counts, wrap_labels(groups, is_text)])

    def histcounts2(it, a):
        if len(a) != 4:
            raise EvalError("histcounts2 چهار ورودی می‌خواهد: "
                            "N = histcounts2(x, y, xedges, yedges)")
        x = numeric_vec(a[0], "histcounts2", "x")
        y = numeric_vec(a[1], "histcounts2", "y")
        if len(x) != len(y):
            raise EvalError("histcounts2: x و y هم‌طول‌اند")
        edges = []
        for i, what in ((2, "xedges"), (3, "yedges")):
            e = numeric_vec(a[i], "histcounts2", what)
            if len(e) < 2 or np.any(np.diff(e) <= 0) \
                    or not np.all(np.isfinite(e)):
                raise EvalError(f"histcounts2: {what} باید صعودی و "
                                "دست‌کم دو لبه داشته باشد")
            edges.append(e)
        N, _, _ = np.histogram2d(x, y, bins=edges)
        return N

    def pivot(it, a):
        if len(a) not in (3, 4):
            raise EvalError("pivot سه یا چهار ورودی می‌خواهد: "
                            "[M, rlab, clab] = pivot(rows, cols, vals, "
                            "'mean')")
        rows, r_text = labels(a[0], "pivot", "rows")
        cols, c_text = labels(a[1], "pivot", "cols")
        vals = numeric_vec(a[2], "pivot", "vals")
        if not (len(rows) == len(cols) == len(vals)):
            raise EvalError("pivot: rows و cols و vals هم‌طول‌اند")
        method = "mean"
        if len(a) == 4:
            t = H["text_of"](a[3])
            if t is None or t.strip().lower() not in \
                    ("mean", "sum", "count", "min", "max"):
                raise EvalError("pivot: روش یکی از mean، sum، count، "
                                "min، max است")
            method = t.strip().lower()
        rlab, clab = uniq_sorted(rows), uniq_sorted(cols)
        ri = {key(v): i for i, v in enumerate(rlab)}
        ci = {key(v): i for i, v in enumerate(clab)}
        buckets = {}
        for r, c, v in zip(rows, cols, vals):
            buckets.setdefault((ri[key(r)], ci[key(c)]), []).append(v)
        M = np.full((len(rlab), len(clab)),
                    0.0 if method == "count" else np.nan)
        for (i, j), vs in buckets.items():
            arr = np.array(vs)
            M[i, j] = {"mean": arr.mean(), "sum": arr.sum(),
                       "count": float(len(arr)), "min": arr.min(),
                       "max": arr.max()}[method]
        return multi_out(it, [M, wrap_labels(rlab, r_text),
                              wrap_labels(clab, c_text)])

    cat = "آمار و احتمال"
    return {
        "groupcounts": (groupcounts,
                        "[counts, groups] = groupcounts(x)\n"
                        "شمار هر مقدار یکتا در x (عددی یا سلول رشته‌ای)؛ "
                        "groups مرتب است و NaN گروهی جدا در پایان می‌آید.\n"
                        "مثال: [c, g] = groupcounts([1 2 2 3 3 3])",
                        (1, 2), cat),
        "histcounts2": (histcounts2,
                        "N = histcounts2(x, y, xedges, yedges)\n"
                        "هیستوگرام دوبعدی: N(i,j) شمار نقاطی که x در بازهٔ "
                        "i و y در بازهٔ j است؛ بازهٔ واپسین لبهٔ راست را هم "
                        "دربر می‌گیرد و نقاط بیرون لبه‌ها شمرده نمی‌شوند.\n"
                        "مثال: N = histcounts2([0.5 1.5], [0.5 0.5], [0 1 2], [0 1])",
                        (4, 1), cat),
        "pivot": (pivot,
                  "[M, rlab, clab] = pivot(rows, cols, vals, method)\n"
                  "جدول محوری: M(i,j) تجمیع vals برای سطر rlab(i) و ستون "
                  "clab(j) با روش mean (پیش‌فرض)، sum، count، min یا max؛ "
                  "خانهٔ بی‌داده NaN است (در count صفر).\n"
                  "مثال: [M, r, c] = pivot({'a','a','b'}, {'x','y','x'}, [1 2 3])",
                  (-1, 3), cat),
    }
