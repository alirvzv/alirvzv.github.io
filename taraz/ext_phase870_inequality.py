"""Phase 870: inequality indices (inequality).

One call, the standard battery on a nonnegative distribution x:
Gini (mean absolute difference form), Theil T (GE(1)), Theil L /
mean log deviation (GE(0), Inf when zeros are present), Atkinson
at epsilon 0.5 and 1, Hoover (Robin Hood), coefficient of
variation, and the Lorenz curve points.  With a group label per
observation, Theil T is decomposed into between-group and
within-group parts, which sum to the total exactly.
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
            raise EvalError(f"inequality: {name} بردار عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"inequality: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(f"inequality: {name} بردار ناتهی است")
        arr = arr.ravel()
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"inequality: {name} متناهی است")
        return arr

    def inequality(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "inequality یک یا دو ورودی می‌خواهد: "
                "[gini, info] = inequality(x, groups)")
        x = vector(a[0], "x")
        if x.size < 2:
            raise EvalError("inequality: دست‌کم دو مشاهده لازم است")
        if x.size > 1000000:
            raise EvalError("inequality: مشاهده‌ها بیش از اندازه‌اند")
        if np.any(x < 0):
            raise EvalError("inequality: مقادیر نامنفی‌اند")
        total = float(x.sum())
        if total <= 0:
            raise EvalError(
                "inequality: مجموع مقادیر مثبت است (همه صفر نیستند)")
        n = x.size
        mean = total / n
        ordered = np.sort(x)
        # Gini by the ranked formula.
        ranks = np.arange(1, n + 1)
        gini = float((2.0 * (ranks * ordered).sum()) / (n * total)
                     - (n + 1.0) / n)
        ratio = x / mean
        positive = x > 0
        theil_t = float(np.sum(ratio[positive]
                               * np.log(ratio[positive])) / n)
        if np.all(positive):
            theil_l = float(-np.sum(np.log(ratio)) / n)
            atkinson1 = float(1.0 - math.exp(np.log(x).mean()) / mean)
        else:
            theil_l = math.inf
            atkinson1 = 1.0
        atkinson05 = float(
            1.0 - (np.sqrt(x).mean() ** 2) / mean)
        hoover = float(np.abs(x - mean).sum() / (2.0 * total))
        cv = float(x.std() / mean)
        lorenz = np.zeros((2, n + 1))
        lorenz[0] = np.arange(n + 1) / n
        lorenz[1, 1:] = np.cumsum(ordered) / total
        # Theil decomposition by group.
        between = 0.0
        within = theil_t
        group_means = np.zeros((1, 0))
        n_groups = 0
        if len(a) == 2:
            groups = vector(a[1], "groups")
            if groups.size != n:
                raise EvalError(
                    "inequality: groups هم‌طول x است (برچسب هر مشاهده)")
            labels = sorted(set(float(g) for g in groups))
            n_groups = len(labels)
            between = 0.0
            within = 0.0
            means = []
            for label in labels:
                member = x[groups == label]
                share_income = member.sum() / total
                share_pop = member.size / n
                gmean = member.mean()
                means.append(gmean)
                if share_income > 0:
                    between += share_income * math.log(
                        share_income / share_pop)
                    if gmean > 0:
                        r = member / gmean
                        pos = member > 0
                        g_theil = float(
                            np.sum(r[pos] * np.log(r[pos]))
                            / member.size)
                        within += share_income * g_theil
            group_means = np.array([means])
        fields = ["gini", "theilT", "theilL", "atkinson05",
                  "atkinson1", "hoover", "cv", "mean", "median",
                  "lorenz", "theilBetween", "theilWithin",
                  "groupMeans", "nGroups", "n"]
        row = {
            "gini": num(gini),
            "theilT": num(theil_t),
            "theilL": num(theil_l),
            "atkinson05": num(atkinson05),
            "atkinson1": num(atkinson1),
            "hoover": num(hoover),
            "cv": num(cv),
            "mean": num(mean),
            "median": num(float(np.median(x))),
            "lorenz": lorenz,
            "theilBetween": num(between),
            "theilWithin": num(within),
            "groupMeans": group_means,
            "nGroups": num(n_groups),
            "n": num(n),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(gini), info])

    return {
        "inequality": (
            inequality,
            "[gini, info] = inequality(x, groups)\n"
            "شاخص‌های نابرابری توزیع نامنفی x در یک فراخوانی: ضریب "
            "جینی، تیل T و تیل L (انحراف لگاریتمی میانگین؛ با صفر "
            "در داده بی‌نهایت)، اتکینسون با اپسیلون ۰٫۵ و ۱، هوور، "
            "ضریب تغییرات و نقاط منحنی لورنس. با برچسب گروه هر "
            "مشاهده در groups، تیل T به جزء بین‌گروهی و درون‌گروهی "
            "تجزیه می‌شود که جمعشان دقیقاً تیل کل است. برابری کامل "
            "همهٔ شاخص‌ها را صفر می‌کند.\n"
            "مثال: [gini, info] = inequality([0 0 0 10])",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
