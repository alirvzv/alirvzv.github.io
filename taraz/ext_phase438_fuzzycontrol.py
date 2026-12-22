"""Phase 438: fuzzy control, Mamdani and Sugeno (fuzzycontrol).

fuzzycontrol(x, centers, widths, consequents, mode[, outWidth])
evaluates a single-input rule base "if x is A_i then y is B_i"
with Gaussian antecedents A_i = exp(-(x-c_i)^2/(2 w_i^2)) for every
x in the vector x.  mode 'sugeno' is zero-order Sugeno (weighted
average of the constant consequents); mode 'mamdani' clips
triangular consequent sets of half-width outWidth centred at the
consequents, aggregates by max and defuzzifies by centroid on a
fine output grid.  Returns [y, firing] with the firing strengths.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]

    def vec(name, v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"{name}: {what} باید بردار عددی باشد") \
                from None
        if a.size == 0 or min(a.shape) != 1 or \
                not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: {what} بردار ناتهی و متناهی است")
        return a.ravel()

    def fuzzycontrol(it, a):
        if len(a) not in (5, 6):
            raise EvalError("fuzzycontrol پنج یا شش ورودی می‌خواهد: "
                            "[y, firing] = fuzzycontrol(x, centers, "
                            "widths, consequents, mode, outWidth)")
        x = vec("fuzzycontrol", a[0], "x")
        centers = vec("fuzzycontrol", a[1], "centers")
        widths = vec("fuzzycontrol", a[2], "widths")
        cons = vec("fuzzycontrol", a[3], "consequents")
        nr = len(centers)
        if len(cons) != nr:
            raise EvalError("fuzzycontrol: شمار consequents با centers "
                            "برابر نیست")
        if len(widths) == 1:
            widths = np.full(nr, widths[0])
        if len(widths) != nr or np.any(widths <= 0):
            raise EvalError("fuzzycontrol: widths مثبت و هم‌شمار "
                            "قاعده‌هاست")
        mode = H["text_of"](a[4])
        if mode is None or mode.strip().lower() not in ("sugeno",
                                                        "mamdani"):
            raise EvalError("fuzzycontrol: mode یا 'sugeno' است یا "
                            "'mamdani'")
        mode = mode.strip().lower()
        if len(a) == 6:
            try:
                out_w = float(H["scalar"](a[5]))
            except EvalError:
                raise EvalError("fuzzycontrol: outWidth اسکالر است") \
                    from None
            if out_w <= 0 or not np.isfinite(out_w):
                raise EvalError("fuzzycontrol: outWidth مثبت است")
        else:
            span = np.max(cons) - np.min(cons)
            out_w = span / max(nr - 1, 1) if span > 0 else 1.0

        firing = np.exp(-0.5 * ((x[:, None] - centers[None, :]) /
                                widths[None, :]) ** 2)
        if mode == "sugeno":
            y = firing @ cons / np.sum(firing, axis=1)
        else:
            lo = np.min(cons) - out_w
            hi = np.max(cons) + out_w
            grid = np.linspace(lo, hi, 4001)
            tri = np.maximum(0.0, 1.0 - np.abs(
                grid[None, :] - cons[:, None]) / out_w)
            y = np.zeros(len(x))
            for i in range(len(x)):
                agg = np.max(np.minimum(firing[i][:, None], tri),
                             axis=0)
                y[i] = np.sum(grid * agg) / np.sum(agg)
        return multi_out(it, [y.reshape(-1, 1), firing])

    return {"fuzzycontrol": (
        fuzzycontrol,
        "[y, firing] = fuzzycontrol(x, centers, widths, consequents, "
        "mode, outWidth)\n"
        "کنترل فازی تک‌ورودی با پیش‌فرض‌های گاوسی: mode سوگنو میانگین "
        "وزنی پیامدهای ثابت و ممدانی برش مجموعه‌های مثلثی پیامد، "
        "تجمیع بیشینه و مرکز ثقل است؛ firing قدرت آتش هر قاعده برای هر "
        "x را می‌دهد.\n"
        "مثال: [y, f] = fuzzycontrol([-1 0 1], [-1 0 1], 0.5, "
        "[-2 0 2], 'sugeno')",
        (6, 2), "کنترل و سیستم")}
