"""Phase 203: Taguchi orthogonal arrays, S/N ratios, level effects."""
import itertools
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _matrix(v, what, fname):
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or np.iscomplexobj(a):
            raise EvalError(f"{fname}: {what} باید ماتریس عددی حقیقی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"{fname}: {what} باید ماتریس دوبعدی ناتهی باشد")
        return a

    def _oa(level, runs):
        """All strength-2 columns of the GF(level) linear array."""
        k = round(math.log(runs, level))
        if level ** k != runs:
            raise EvalError("taguchi: آرایهٔ خواسته‌شده وجود ندارد")
        factors = []
        for coeffs in itertools.product(range(level), repeat=k):
            if all(c == 0 for c in coeffs):
                continue
            first = next(c for c in coeffs if c != 0)
            if first != 1:  # one representative per scalar multiple
                continue
            factors.append(coeffs)
        design = np.zeros((runs, len(factors)))
        for r, digits in enumerate(
                itertools.product(range(level), repeat=k)):
            for j, coeffs in enumerate(factors):
                design[r, j] = sum(c * d for c, d in zip(coeffs, digits)) \
                    % level + 1
        return design

    _ARRAYS = {2: [4, 8, 16], 3: [9, 27]}

    def taguchi(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "taguchi یک یا دو ورودی می‌خواهد: "
                "[design, info] = taguchi(levels, runs)")
        levels = _matrix(a[0], "levels", "taguchi").ravel()
        if not np.all(np.isfinite(levels)) \
                or not np.all(levels == np.round(levels)):
            raise EvalError("taguchi: levels شمار سطح هر عامل و صحیح است")
        levels = [int(x) for x in levels]
        if len(set(levels)) != 1 or levels[0] not in (2, 3):
            raise EvalError(
                "taguchi: همهٔ عامل‌ها باید هم‌سطح و 2 یا 3 سطحی باشند")
        level = levels[0]
        nf = len(levels)
        capacity = {4: 3, 8: 7, 16: 15, 9: 4, 27: 13}
        if len(a) == 2:
            rv = _matrix(a[1], "runs", "taguchi")
            if rv.size != 1 or rv.ravel()[0] != int(rv.ravel()[0]):
                raise EvalError("taguchi: runs باید عدد صحیح باشد")
            runs = int(rv.ravel()[0])
            if runs not in _ARRAYS[level]:
                raise EvalError(
                    f"taguchi: برای عامل {level}سطحی آرایه‌های موجود: "
                    + "، ".join(f"L{r}" for r in _ARRAYS[level]))
            if nf > capacity[runs]:
                raise EvalError(
                    f"taguchi: آرایهٔ L{runs} حداکثر {capacity[runs]} "
                    f"عامل {level}سطحی می‌گیرد، {nf} داده شد")
        else:
            runs = next((r for r in _ARRAYS[level]
                         if capacity[r] >= nf), None)
            if runs is None:
                raise EvalError(
                    f"taguchi: {nf} عامل {level}سطحی از بزرگ‌ترین "
                    f"آرایهٔ موجود (L{_ARRAYS[level][-1]}) بیشتر است")
        design = _oa(level, runs)[:, :nf]
        info = H["StructArray"](
            ["array", "runs", "factors", "levels", "dof"],
            [[{"array": f"L{runs}",
               "runs": np.array([[float(runs)]]),
               "factors": np.array([[float(nf)]]),
               "levels": np.array([[float(level)]]),
               "dof": np.array([[float(runs - 1 - nf * (level - 1))]])}]])
        return H["multi_out"](it, [design, info])

    def snratio(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "snratio یک یا دو ورودی می‌خواهد: "
                "sn = snratio(y, 'smaller'|'larger'|'nominal')")
        y = _matrix(a[0], "y", "snratio")
        if not np.all(np.isfinite(y)):
            raise EvalError("snratio: پاسخ‌ها باید متناهی باشند")
        kind = "smaller"
        if len(a) == 2:
            kind = H["text_of"](a[1])
            if kind is None:
                raise EvalError("snratio: نوع نسبت رشته است")
            kind = kind.strip().lower()
            aliases = {"s": "smaller", "l": "larger", "n": "nominal",
                       "smaller-the-better": "smaller",
                       "larger-the-better": "larger",
                       "nominal-the-best": "nominal"}
            kind = aliases.get(kind, kind)
            if kind not in ("smaller", "larger", "nominal"):
                raise EvalError(
                    "snratio: نوع یکی از 'smaller' و 'larger' و "
                    "'nominal' است")
        if kind == "smaller":
            msd = np.mean(y ** 2, axis=1)
            if np.any(msd <= 0):
                raise EvalError(
                    "snratio: در smaller پاسخ همه‌صفر نسبت بی‌نهایت می‌دهد")
            sn = -10 * np.log10(msd)
        elif kind == "larger":
            if np.any(y <= 0):
                raise EvalError(
                    "snratio: در larger همهٔ پاسخ‌ها باید مثبت باشند")
            sn = -10 * np.log10(np.mean(1.0 / y ** 2, axis=1))
        else:
            if y.shape[1] < 2:
                raise EvalError(
                    "snratio: در nominal دست‌کم دو تکرار در هر سطر لازم است")
            mean = y.mean(axis=1)
            var = y.var(axis=1, ddof=1)
            if np.any(var <= 0) or np.any(mean == 0):
                raise EvalError(
                    "snratio: در nominal میانگین ناصفر و واریانس مثبت لازم است")
            sn = 10 * np.log10(mean ** 2 / var)
        return sn.reshape(-1, 1)

    def taguchieffects(it, a):
        if len(a) != 2:
            raise EvalError(
                "taguchieffects دو ورودی می‌خواهد: "
                "[effects, best] = taguchieffects(design, sn)")
        design = _matrix(a[0], "design", "taguchieffects")
        sn = _matrix(a[1], "sn", "taguchieffects").ravel()
        if design.shape[0] != sn.size:
            raise EvalError(
                "taguchieffects: شمار سطرهای design و طول sn باید برابر باشد")
        if not np.all(np.isfinite(design)) or not np.all(np.isfinite(sn)) \
                or not np.all(design == np.round(design)) \
                or np.any(design < 1):
            raise EvalError(
                "taguchieffects: design کد سطح صحیح مثبت و sn متناهی است")
        max_level = int(design.max())
        nf = design.shape[1]
        effects = np.full((nf, max_level), np.nan)
        best = np.zeros((1, nf))
        for j in range(nf):
            for lev in range(1, int(design[:, j].max()) + 1):
                mask = design[:, j] == lev
                if not np.any(mask):
                    raise EvalError(
                        f"taguchieffects: سطح {lev} عامل {j + 1} در طرح نیست")
                effects[j, lev - 1] = sn[mask].mean()
            best[0, j] = int(np.nanargmax(effects[j])) + 1
        return H["multi_out"](it, [effects, best])

    cat = "جعبه‌ابزار مهندسی صنایع"
    return {
        "taguchi": (taguchi,
                    "[design, info] = taguchi(levels, runs)\n"
                    "آرایهٔ متعامد تاگوچی برای عامل‌های هم‌سطح 2 یا 3سطحی "
                    "(L4 و L8 و L16 یا L9 و L27)؛ کوچک‌ترین آرایهٔ کافی خودکار "
                    "برگزیده می‌شود و runs آن را صریح می‌کند. design کد سطح هر "
                    "اجرا (1..L) و info نام آرایه و درجهٔ آزادی خطا را دارد.\n"
                    "مثال: [design, info] = taguchi([2 2 2]);",
                    (-1, 2), cat),
        "snratio": (snratio,
                    "sn = snratio(y, 'smaller'|'larger'|'nominal')\n"
                    "نسبت سیگنال به نویز تاگوچی بر حسب دسی‌بل؛ هر سطر y تکرارهای "
                    "یک اجراست. smaller یعنی ‎-10log10(mean(y²))‎، larger یعنی "
                    "‎-10log10(mean(1/y²))‎ و nominal یعنی ‎10log10(mean²/var)‎.\n"
                    "مثال: sn = snratio([1 1; 2 2], 'smaller');",
                    (-1, 1), cat),
        "taguchieffects": (taguchieffects,
                           "[effects, best] = taguchieffects(design, sn)\n"
                           "میانگین نسبت S/N در هر سطح هر عامل (effects، سطر هر "
                           "عامل) و سطح بهینهٔ هر عامل از بیشینهٔ S/N (best).\n"
                           "مثال: [effects, best] = taguchieffects(taguchi([2 2]), [1; 2; 3; 4]);",
                           (2, 2), cat),
    }
