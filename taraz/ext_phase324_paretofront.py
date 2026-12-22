"""Phase 324: exact Pareto frontier, hypervolume, crowding.

multiobj (phase 221) generates Pareto points of an LP by the
epsilon-constraint method; this analyses any candidate set (from
a heuristic, a simulation, an enumeration): paretofront extracts
the nondominated subset for minimisation, computes the exact
dominated hypervolume against a reference point (2 or 3
objectives, by sweep / slice decomposition -- no Monte Carlo),
the ideal and nadir points of the front, and NSGA-II crowding
distances so the most isolated trade-offs are identifiable.
Duplicates are kept once in the front indices (first occurrence).
"""
import numpy as np


def _hypervolume(F, ref):
    """Exact dominated hypervolume for minimisation, 2D or 3D."""
    F = F[np.all(F < ref, axis=1)]
    if len(F) == 0:
        return 0.0
    # Keep only nondominated points first.
    keep = []
    for i in range(len(F)):
        if not np.any(np.all(F <= F[i], axis=1)
                      & np.any(F < F[i], axis=1)):
            keep.append(i)
    F = F[keep]
    if F.shape[1] == 2:
        F = F[np.argsort(F[:, 0])]
        hv, prev_y = 0.0, ref[1]
        for x, y in F:
            hv += (ref[0] - x) * (prev_y - y) if y < prev_y else 0.0
            prev_y = min(prev_y, y)
        # The sweep above double-counts nothing: strips are
        # disjoint in y.  Equivalent rectangle union area.
        return float(hv)
    # 3D: slice along z; each slab's cross-section is a 2D
    # dominated area of the points with z <= slab top.
    zs = sorted(set(F[:, 2].tolist()))
    hv = 0.0
    for i, z in enumerate(zs):
        z_top = zs[i + 1] if i + 1 < len(zs) else ref[2]
        if z_top <= z:
            continue
        sub = F[F[:, 2] <= z + 1e-15][:, :2]
        hv += (z_top - z) * _hypervolume(sub, ref[:2])
    return float(hv)


def register(H):
    np_ = H["np"]
    EvalError = H["EvalError"]

    def mat(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"paretofront: {name} باید ماتریس عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"paretofront: {name} باید ماتریس عددی باشد")
        a = np_.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(
                f"paretofront: {name} ماتریس دوبعدی ناتهی می‌خواهد")
        if not np_.all(np_.isfinite(a)):
            raise EvalError(
                f"paretofront: {name} مقدار نامتناهی یا NaN دارد")
        return a

    def paretofront(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "paretofront یک یا دو ورودی می‌خواهد: "
                "[idx, info] = paretofront(F, ref)")
        F = mat("F", a[0])
        n, d = F.shape
        if d < 2:
            raise EvalError(
                "paretofront: F دست‌کم دو ستون هدف می‌خواهد، هر "
                "سطر یک نامزد و همهٔ هدف‌ها کمینه‌سازی")
        if len(a) == 2:
            ref = mat("ref", a[1]).ravel()
            if ref.size != d:
                raise EvalError(
                    f"paretofront: ref نقطهٔ مرجع {d} مؤلفه‌ای است")
        else:
            ref = F.max(axis=0) + 0.1 * (F.max(axis=0)
                                          - F.min(axis=0) + 1.0)
        # Nondominated mask; exact duplicates keep first only.
        idx = []
        for i in range(n):
            dominated = False
            for j in range(n):
                if j == i:
                    continue
                if np_.all(F[j] <= F[i]) and (
                        np_.any(F[j] < F[i]) or j < i
                        and np_.all(F[j] == F[i])):
                    dominated = True
                    break
            if not dominated:
                idx.append(i)
        front = F[idx]
        order = np_.lexsort(front.T[::-1])
        idx_sorted = [idx[i] for i in order]
        front = front[order]
        hv = (_hypervolume(front, ref) if d in (2, 3)
              else float("nan"))
        # NSGA-II crowding distance on the front.
        m = len(front)
        crowd = np_.zeros(m)
        if m > 2:
            for j in range(d):
                o = np_.argsort(front[:, j], kind="stable")
                span = front[o[-1], j] - front[o[0], j]
                crowd[o[0]] = crowd[o[-1]] = np_.inf
                if span > 0:
                    for t in range(1, m - 1):
                        if np_.isfinite(crowd[o[t]]):
                            crowd[o[t]] += (
                                front[o[t + 1], j]
                                - front[o[t - 1], j]) / span
        elif m == 2:
            crowd[:] = np_.inf
        info = H["StructArray"](
            ["front", "hypervolume", "ideal", "nadir", "crowding",
             "ref", "nDominated"],
            [[{"front": front,
               "hypervolume": np_.array([[hv]]),
               "ideal": front.min(axis=0).reshape(1, -1),
               "nadir": front.max(axis=0).reshape(1, -1),
               "crowding": crowd.reshape(-1, 1),
               "ref": ref.reshape(1, -1),
               "nDominated": np_.array([[float(n - m)]])}]])
        return H["multi_out"](
            it, [np_.array([[float(i + 1) for i in idx_sorted]]),
                 info])

    help_text = (
        "[idx, info] = paretofront(F, ref)\n"
        "مرز پارتوی دقیق یک مجموعه نامزد: هر سطر F یک نامزد و هر "
        "ستون یک هدف کمینه‌سازی است و ref نقطهٔ مرجع ابرحجم "
        "(پیش‌فرض: بیشینهٔ هر هدف به‌علاوهٔ ده درصد دامنه). idx "
        "شمارهٔ سطرهای نامغلوب به ترتیب صعودی هدف نخست است؛ "
        "نامزدی مغلوب است اگر نامزد دیگری در همهٔ هدف‌ها "
        "بهتر-یا-برابر و در دست‌کم یکی اکیداً بهتر باشد و "
        "تکراری‌ها یک بار می‌مانند. info.front خود مرز، "
        "info.hypervolume ابرحجم مغلوب دقیق نسبت به ref برای دو "
        "یا سه هدف (با جاروب و برش‌بندی، نه مونت‌کارلو؛ برای "
        "هدف بیشتر NaN)، info.ideal و info.nadir بهترین و "
        "بدترین هر هدف روی مرز و info.crowding فاصلهٔ ازدحام "
        "NSGA-II هر نقطهٔ مرزی است تا منزوی‌ترین مصالحه‌ها دیده "
        "شوند. خروجی تکی همان idx است.\n"
        "مثال: [idx, info] = paretofront([1 4; 2 2; 4 1; 3 3], "
        "[5 5])")
    return {"paretofront": (paretofront, help_text, (-1, 2),
                             "جعبه‌ابزار مهندسی صنایع")}
