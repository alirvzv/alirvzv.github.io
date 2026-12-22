"""Phase 570: valueengineering -- function-cost value analysis.

Each component/function carries a cost and an importance weight
(e.g. from pairwise comparison).  The value index
importanceShare/costShare flags over-costed functions (< 1) and
under-funded ones (> 1); potential saving aligns each cost share to
its importance share at the target total cost.  Optional design
alternatives are scored on weighted criteria and ranked by value
(score per unit cost), and the target-cost gap is reported.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "جعبه‌ابزار مهندسی صنایع"
    OPTS = ["TargetCost", "AltCost", "AltScore", "CriteriaWeights"]

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"valueengineering: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"valueengineering: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"valueengineering: {what} ماتریس متناهی ناتهی است")
        return a

    def valueengineering(it, a):
        if len(a) < 2:
            raise EvalError("valueengineering: [table, info] = "
                            "valueengineering(cost, importance)")
        cost = mat(a[0], "cost").ravel()
        importance = mat(a[1], "importance").ravel()
        if cost.size != importance.size:
            raise EvalError("valueengineering: cost و importance هم‌طول‌اند")
        n = cost.size
        if n > 1000:
            raise EvalError("valueengineering: حداکثر 1000 جزء/کارکرد")
        if np.any(cost < 0) or np.any(importance < 0):
            raise EvalError("valueengineering: هزینه و اهمیت نامنفی‌اند")
        if cost.sum() <= 0 or importance.sum() <= 0:
            raise EvalError("valueengineering: مجموع هزینه و اهمیت مثبت است")
        opts = H["name_value"]("valueengineering", list(a[2:]), OPTS)
        total = float(cost.sum())
        target = float(H["scalar"](opts["TargetCost"])) \
            if "TargetCost" in opts else total
        if target <= 0:
            raise EvalError("valueengineering: TargetCost مثبت است")

        cost_share = cost / total
        imp_share = importance / importance.sum()
        value_index = np.where(cost_share > 0,
                               imp_share / np.maximum(cost_share, 1e-12),
                               np.inf)
        mismatch = cost_share - imp_share
        aligned = target * imp_share
        saving = np.maximum(cost - aligned, 0.0)
        order = np.argsort(-mismatch, kind="stable")
        table = np.column_stack([
            order + 1.0, cost[order], cost_share[order],
            imp_share[order], value_index[order], mismatch[order],
            saving[order]])

        alt_table = np.zeros((0, 4))
        best_alt = 0.0
        if "AltCost" in opts or "AltScore" in opts:
            if "AltCost" not in opts or "AltScore" not in opts:
                raise EvalError("valueengineering: AltCost و AltScore "
                                "با هم می‌آیند")
            alt_cost = mat(opts["AltCost"], "AltCost").ravel()
            alt_score = mat(opts["AltScore"], "AltScore")
            if alt_score.shape[0] != alt_cost.size:
                raise EvalError("valueengineering: سطرهای AltScore باید "
                                "شمار گزینه‌ها باشد")
            if np.any(alt_cost <= 0) or np.any(alt_score < 0):
                raise EvalError("valueengineering: AltCost مثبت و "
                                "AltScore نامنفی است")
            crit = alt_score.shape[1]
            if "CriteriaWeights" in opts:
                w = mat(opts["CriteriaWeights"],
                        "CriteriaWeights").ravel()
                if w.size != crit or np.any(w < 0) or w.sum() <= 0:
                    raise EvalError("valueengineering: CriteriaWeights "
                                    f"بردار {crit} عضوی نامنفی با مجموع "
                                    "مثبت است")
            else:
                w = np.ones(crit)
            w = w / w.sum()
            score = alt_score @ w
            value = score / alt_cost
            rank_order = np.argsort(-value, kind="stable")
            rank = np.empty_like(rank_order, dtype=float)
            rank[rank_order] = np.arange(1, alt_cost.size + 1)
            alt_table = np.column_stack([alt_cost, score, value, rank])
            best_alt = float(rank_order[0] + 1)

        fields = ["totalCost", "targetCost", "targetGap",
                  "requiredReductionPct", "totalPotentialSaving",
                  "overCostedCount", "worstItem", "altTable",
                  "bestAlternative"]
        info = H["StructArray"](fields, [[{
            "totalCost": np.array([[total]]),
            "targetCost": np.array([[target]]),
            "targetGap": np.array([[total - target]]),
            "requiredReductionPct": np.array(
                [[100.0 * (total - target) / total]]),
            "totalPotentialSaving": np.array([[float(saving.sum())]]),
            "overCostedCount": np.array(
                [[float(np.sum(value_index < 1 - 1e-12))]]),
            "worstItem": np.array([[float(order[0] + 1)]]),
            "altTable": alt_table,
            "bestAlternative": np.array([[best_alt]]),
        }]])
        return H["multi_out"](it, [table, info])

    help_text = (
        "[table, info] = valueengineering(cost, importance, 'TargetCost', t, 'AltCost', c, 'AltScore', s)\n"
        "مهندسی ارزش و تحلیل کارکرد-هزینه: cost هزینهٔ هر جزء/کارکرد و importance وزن اهمیت آن "
        "(مثلاً از مقایسهٔ زوجی) است. شاخص ارزش سهم اهمیت تقسیم بر سهم هزینه است؛ کمتر از 1 یعنی "
        "کارکرد بیش‌ازحد گران و بیشتر از 1 یعنی کم‌سرمایه. table سطرها را به ترتیب ناهمخوانی "
        "costShare-importanceShare نزولی می‌چیند با ستون‌های [item cost costShare importanceShare "
        "valueIndex mismatch potentialSaving] که potentialSaving صرفهٔ هم‌ترازکردن سهم هزینه با "
        "سهم اهمیت در هزینهٔ هدف TargetCost (پیش‌فرض هزینهٔ کنونی) است. گزینه‌های طراحی با AltCost و "
        "AltScore (گزینه×معیار) و CriteriaWeights امتیاز وزن‌دار می‌گیرند و بر پایهٔ ارزش "
        "(امتیاز بر هزینه) رتبه‌بندی می‌شوند؛ info شکاف هزینهٔ هدف و درصد کاهش لازم و بهترین گزینه را دارد.\n"
        "مثال: [table, info] = valueengineering([60 30 10], [50 30 20], 'TargetCost', 90)")
    return {"valueengineering": (valueengineering, help_text, (-1, 2), CAT)}
