"""Phase 861: decision under uncertainty (minimaxregret).

Payoff matrix P (actions x states).  Savage minimax regret is
the headline criterion; maximin, maximax, Laplace and Hurwicz
(alpha = optimism weight) are reported alongside so the choice
can be defended criterion by criterion.  'cost' flips every
criterion to a cost matrix.  Ties break to the lowest index.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def matrix(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"{name}: ورودی ماتریس عددی است، نه رشته")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"{name}: ورودی مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.size == 0:
            raise EvalError(f"{name}: ورودی ماتریس ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"{name}: همهٔ خانه‌ها متناهی‌اند")
        return arr

    def minimaxregret(it, a):
        if not 1 <= len(a) <= 3:
            raise EvalError(
                "minimaxregret یک تا سه ورودی می‌خواهد: "
                "[choice, info] = minimaxregret(P, alpha, 'cost')")
        P = matrix(a[0], "minimaxregret")
        if P.shape[0] > 10000 or P.shape[1] > 10000:
            raise EvalError("minimaxregret: ماتریس بیش از اندازه بزرگ است")
        alpha = 0.5
        cost = False
        for v in a[1:]:
            t = H["text_of"](v)
            if t is not None:
                if t.strip().lower() not in ("cost", "payoff"):
                    raise EvalError(
                        "minimaxregret: گزینهٔ متنی 'cost' یا 'payoff' است")
                cost = t.strip().lower() == "cost"
            else:
                try:
                    alpha = float(H["scalar"](v))
                except (EvalError, TypeError, ValueError):
                    raise EvalError(
                        "minimaxregret: alpha عددی میان ۰ و ۱ است") from None
                if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
                    raise EvalError(
                        "minimaxregret: alpha عددی میان ۰ و ۱ است")
        # Work in payoff space; a cost matrix is negated once.
        Q = -P if cost else P
        best_in_state = Q.max(axis=0)
        regret = best_in_state[None, :] - Q
        max_regret = regret.max(axis=1)
        choice = int(np.argmin(max_regret)) + 1
        worst = Q.min(axis=1)
        best = Q.max(axis=1)
        laplace = Q.mean(axis=1)
        hurwicz = alpha * best + (1.0 - alpha) * worst
        # Report criterion values in the caller's own units.
        sign = -1.0 if cost else 1.0
        fields = ["regret", "maxRegret", "worstCase", "bestCase",
                  "laplace", "hurwicz", "alpha", "maximinChoice",
                  "maximaxChoice", "laplaceChoice", "hurwiczChoice",
                  "nActions", "nStates", "mode"]
        row = {
            "regret": regret,
            "maxRegret": np.array([max_regret]),
            "worstCase": np.array([sign * worst]),
            "bestCase": np.array([sign * best]),
            "laplace": np.array([sign * laplace]),
            "hurwicz": np.array([sign * hurwicz]),
            "alpha": num(alpha),
            "maximinChoice": num(int(np.argmax(worst)) + 1),
            "maximaxChoice": num(int(np.argmax(best)) + 1),
            "laplaceChoice": num(int(np.argmax(laplace)) + 1),
            "hurwiczChoice": num(int(np.argmax(hurwicz)) + 1),
            "nActions": num(P.shape[0]),
            "nStates": num(P.shape[1]),
            "mode": "cost" if cost else "payoff",
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(choice), info])

    return {
        "minimaxregret": (
            minimaxregret,
            "[choice, info] = minimaxregret(P, alpha, 'cost')\n"
            "تصمیم در عدم قطعیت: سطرهای P کنش‌ها و ستون‌هایش "
            "حالت‌های طبیعت‌اند. پشیمانی هر خانه فاصله‌اش تا بهترین "
            "کنش همان حالت است و choice کنشی است که بزرگ‌ترین "
            "پشیمانی‌اش کمینه باشد (معیار سوج). info ماتریس پشیمانی، "
            "بیشینهٔ پشیمانی هر کنش و برنده و مقدار معیارهای ماکسی‌مین، "
            "ماکسی‌ماکس، لاپلاس و هورویچ با وزن خوش‌بینی alpha "
            "(پیش‌فرض ۰٫۵) را می‌دهد؛ با 'cost' ماتریس هزینه است و "
            "همهٔ معیارها وارونه می‌شوند. تساوی به نمایهٔ کوچک‌تر می‌رسد.\n"
            "مثال: [choice, info] = minimaxregret([10 0; 6 6; 0 10])",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
