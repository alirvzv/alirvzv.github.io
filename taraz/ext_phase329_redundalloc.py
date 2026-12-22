"""Phase 329: redundancy allocation by exact dynamic programming.

A series system of stages; stage i gets x_i >= 1 parallel copies
of a component with reliability r_i, unit cost c_i and weight
w_i.  Stage reliability is 1 - (1 - r_i)^x_i and system
reliability the product over stages.  redundalloc chooses the
copy counts maximising system reliability under cost and weight
budgets -- the classical redundancy allocation problem, NP-hard
in general -- exactly by DP over stages keeping the Pareto set
of (cost, weight, log-reliability) states: a state is dropped
only when another is no worse in cost and weight and at least
as reliable, so no optimal solution is ever pruned.  relblock
(phase 233) evaluates a given structure; this optimises it.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def vec(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"redundalloc: {name} باید بردار عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"redundalloc: {name} باید بردار عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or min(a.shape) != 1:
            raise EvalError(f"redundalloc: {name} بردار ناتهی می‌خواهد")
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"redundalloc: {name} مقدار نامتناهی یا NaN دارد")
        return a.ravel()

    def redundalloc(it, a):
        if len(a) != 5:
            raise EvalError(
                "redundalloc پنج ورودی می‌خواهد: [x, rel, info] = "
                "redundalloc(r, c, w, C, W)")
        r = vec("r", a[0])
        c = vec("c", a[1])
        w = vec("w", a[2])
        C = H["scalar"](a[3])
        W = H["scalar"](a[4])
        n = r.size
        if c.size != n or w.size != n:
            raise EvalError(
                "redundalloc: r و c و w هم‌طول‌اند، یک مؤلفه برای "
                "هر مرحلهٔ سری")
        if np.any(r <= 0) or np.any(r >= 1):
            raise EvalError(
                "redundalloc: r قابلیت اطمینان هر قطعه و در بازهٔ "
                "باز (0,1) است")
        if np.any(c <= 0) or np.any(w <= 0):
            raise EvalError(
                "redundalloc: c و w هزینه و وزن هر قطعه و مثبت‌اند")
        if not np.isfinite(C) or not np.isfinite(W) \
                or C <= 0 or W <= 0:
            raise EvalError(
                "redundalloc: C و W بودجهٔ هزینه و وزن و مثبت‌اند")
        if c.sum() > C or w.sum() > W:
            raise EvalError(
                "redundalloc: بودجه حتی برای یک قطعه در هر مرحله "
                "کافی نیست؛ مسئله شدنی نیست")
        # DP states: list of (cost, weight, logrel, choices tuple).
        states = [(0.0, 0.0, 0.0, ())]
        for i in range(n):
            max_x = int(min(C // c[i], W // w[i]))
            # Reserve one copy for every later stage.
            later_c = c[i + 1:].sum()
            later_w = w[i + 1:].sum()
            new_states = []
            for cost, weight, logrel, choices in states:
                for x in range(1, max_x + 1):
                    nc = cost + x * c[i]
                    nw = weight + x * w[i]
                    if nc + later_c > C + 1e-12 \
                            or nw + later_w > W + 1e-12:
                        break
                    stage_rel = 1 - (1 - r[i]) ** x
                    new_states.append(
                        (nc, nw, logrel + np.log(stage_rel),
                         choices + (x,)))
            if not new_states:
                raise EvalError("redundalloc: مسئله شدنی نیست")
            if len(new_states) > 200000:
                raise EvalError(
                    "redundalloc: فضای حالت DP دقیق برای این "
                    "بودجه‌ها بزرگ است")
            # Pareto prune: sort by cost, keep states whose
            # (weight, -logrel) is not dominated.  O(s^2) is fine
            # at the guarded sizes; exactness is what matters.
            keep = []
            for s in new_states:
                dominated = False
                for o in new_states:
                    if o is s:
                        continue
                    if o[0] <= s[0] and o[1] <= s[1] \
                            and o[2] >= s[2] and (
                                o[0] < s[0] or o[1] < s[1]
                                or o[2] > s[2]):
                        dominated = True
                        break
                if not dominated:
                    keep.append(s)
            # Deduplicate identical (cost, weight) keeping best.
            best_by_key = {}
            for s in keep:
                key = (round(s[0], 9), round(s[1], 9))
                if key not in best_by_key \
                        or s[2] > best_by_key[key][2]:
                    best_by_key[key] = s
            states = list(best_by_key.values())
        best = max(states, key=lambda s: s[2])
        x = np.array(best[3], dtype=float)
        stage_rel = 1 - (1 - r) ** x
        rel = float(np.prod(stage_rel))
        info = H["StructArray"](
            ["costUsed", "weightUsed", "stageRel", "nStates"],
            [[{"costUsed": np.array([[float(best[0])]]),
               "weightUsed": np.array([[float(best[1])]]),
               "stageRel": stage_rel.reshape(1, -1),
               "nStates": np.array([[float(len(states))]])}]])
        return H["multi_out"](
            it, [x.reshape(1, -1), np.array([[rel]]), info])

    help_text = (
        "[x, rel, info] = redundalloc(r, c, w, C, W)\n"
        "تخصیص افزونگی بهینه در سیستم سری: هر مرحلهٔ i دست‌کم یک "
        "قطعه با قابلیت اطمینان r(i)، هزینهٔ c(i) و وزن w(i) "
        "می‌گیرد و x(i) قطعهٔ موازی در آن مرحله قابلیت اطمینان "
        "مرحله را 1-(1-r(i))^x(i) می‌کند؛ قابلیت اطمینان سیستم "
        "حاصل‌ضرب مرحله‌هاست. شمار قطعه‌ها زیر بودجهٔ هزینهٔ C و "
        "وزن W دقیق با برنامه‌ریزی پویا بهینه می‌شود: در هر مرحله "
        "مجموعهٔ پارتوی حالت‌های (هزینه، وزن، لگاریتم قابلیت "
        "اطمینان) نگه داشته می‌شود و حالتی فقط وقتی حذف می‌شود که "
        "حالت دیگری در هزینه و وزن بدتر نباشد و دست‌کم همان‌قدر "
        "قابل اعتماد باشد، پس هیچ جواب بهینه‌ای هرس نمی‌شود. "
        "x شمار قطعهٔ هر مرحله، rel قابلیت اطمینان بیشینهٔ سیستم "
        "و info هزینه و وزن مصرف‌شده و قابلیت اطمینان هر مرحله را "
        "دارد. خروجی تکی همان x است.\n"
        "مثال: [x, rel, info] = redundalloc([0.9 0.8], [3 2], "
        "[2 3], 12, 12)")
    return {"redundalloc": (redundalloc, help_text, (5, 3),
                             "جعبه‌ابزار مهندسی صنایع")}
