"""Phase 534: defender/challenger replacement analysis (replacement).

Marginal cost of keeping the defender one more year k:
    MC(k) = op(k) + (S(k-1) - S(k)) + rate * S(k-1)
Keep it while MC(k) is below the challenger's minimum EUAC over all
its possible lives; the first year MC reaches that EUAC, replace.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, name, allow_zero_len=False):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError(f"replacement: {name} باید بردار عددی "
                            "حقیقی باشد")
        arr = np.asarray(arr, dtype=float)
        if min(arr.shape) != 1 or (arr.size == 0 and not allow_zero_len):
            raise EvalError(f"replacement: {name} باید بردار ناتهی باشد")
        flat = arr.ravel()
        if not np.all(np.isfinite(flat)):
            raise EvalError(f"replacement: {name} نباید نامتناهی باشد")
        if np.any(flat < 0):
            raise EvalError(f"replacement: {name} نامنفی است")
        return flat

    def scalar(v, name, nonnegative=True):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) \
                or arr.size != 1:
            raise EvalError(f"replacement: {name} باید اسکالر عددی "
                            "حقیقی باشد")
        x = float(np.asarray(arr, dtype=float).ravel()[0])
        if not np.isfinite(x):
            raise EvalError(f"replacement: {name} نباید نامتناهی باشد")
        if nonnegative and x < 0:
            raise EvalError(f"replacement: {name} نامنفی است")
        return x

    def euac_series(rate, first, op, salvage):
        """EUAC if retired after k years, for k = 1..len(op)."""
        out = []
        pv = first
        for k in range(1, len(op) + 1):
            pv += op[k - 1] / (1.0 + rate) ** k
            net_pv = pv - salvage[k - 1] / (1.0 + rate) ** k
            if rate == 0:
                out.append(net_pv / k)
            else:
                ap = rate * (1.0 + rate) ** k / ((1.0 + rate) ** k - 1)
                out.append(net_pv * ap)
        return np.array(out)

    def replacement(it, a):
        if len(a) != 7:
            raise EvalError(
                "replacement هفت ورودی می‌خواهد: [keepYears, info] = "
                "replacement(rate, salvageNow, defOp, defSalvage, "
                "chalFirst, chalOp, chalSalvage)")
        rate = scalar(a[0], "rate (نرخ تنزیل)", nonnegative=False)
        if rate <= -1:
            raise EvalError("replacement: نرخ تنزیل rate باید بزرگ‌تر "
                            "از ‎-1‎ باشد")
        salvage_now = scalar(a[1], "salvageNow (ارزش اسقاط فعلی مدافع)")
        def_op = vec(a[2], "defOp (هزینهٔ بهره‌برداری مدافع هر سال)")
        def_salv = vec(a[3], "defSalvage (ارزش اسقاط مدافع پس از هر سال)")
        chal_first = scalar(a[4], "chalFirst (قیمت خرید رقیب)")
        chal_op = vec(a[5], "chalOp (هزینهٔ بهره‌برداری رقیب هر سال)")
        chal_salv = vec(a[6], "chalSalvage (ارزش اسقاط رقیب پس از هر سال)")
        if len(def_op) != len(def_salv):
            raise EvalError("replacement: defOp و defSalvage باید "
                            "هم‌طول باشند (عمر باقی‌ماندهٔ مدافع)")
        if len(chal_op) != len(chal_salv):
            raise EvalError("replacement: chalOp و chalSalvage باید "
                            "هم‌طول باشند (عمر رقیب)")

        prev_salv = np.concatenate([[salvage_now], def_salv[:-1]])
        marginal = def_op + (prev_salv - def_salv) + rate * prev_salv
        chal_euac = euac_series(rate, chal_first, chal_op, chal_salv)
        def_euac = euac_series(rate, salvage_now, def_op, def_salv)
        best_life = int(np.argmin(chal_euac)) + 1
        min_euac = float(chal_euac[best_life - 1])
        keep = 0
        for mc in marginal:
            if mc < min_euac:
                keep += 1
            else:
                break
        if keep == 0:
            advice = "replace now"
        elif keep == len(def_op):
            advice = "keep to end of remaining life"
        else:
            advice = "keep then replace"
        fields = ["marginalCosts", "defenderEUAC", "challengerEUAC",
                  "challengerBestLife", "challengerMinEUAC",
                  "recommendation"]
        row = {
            "marginalCosts": marginal.reshape(1, -1),
            "defenderEUAC": def_euac.reshape(1, -1),
            "challengerEUAC": chal_euac.reshape(1, -1),
            "challengerBestLife": num(best_life),
            "challengerMinEUAC": num(min_euac),
            "recommendation": advice,
        }
        return multi_out(it, [num(keep), StructArray(fields, [[row]])])

    return {"replacement": (
        replacement,
        "[keepYears, info] = replacement(rate, salvageNow, defOp, "
        "defSalvage, chalFirst, chalOp, chalSalvage)\n"
        "تحلیل جایگزینی مدافع و رقیب: هزینهٔ نهایی نگه‌داشتن مدافع در "
        "سال k برابر هزینهٔ بهره‌برداری به‌علاوهٔ افت ارزش اسقاط "
        "به‌علاوهٔ بهرهٔ ارزش اسقاط آغاز سال است؛ مدافع تا وقتی "
        "نگه داشته می‌شود که این هزینه از کمترین هزینهٔ سالانهٔ "
        "معادل (EUAC) رقیب در عمر اقتصادی‌اش کمتر باشد. defOp و "
        "defSalvage عمر باقی‌ماندهٔ مدافع و chalOp و chalSalvage عمر "
        "رقیب را سال‌به‌سال می‌دهند. info هزینه‌های نهایی، EUAC هر "
        "دو در هر عمر، عمر اقتصادی رقیب و توصیه را دارد.\n"
        "مثال: [keepYears, info] = replacement(0, 1000, "
        "[100 200 400], [800 600 300], 2000, [100 100 100], "
        "[1500 1000 500])",
        (-1, 2), "مالی و اقتصادسنجی")}
