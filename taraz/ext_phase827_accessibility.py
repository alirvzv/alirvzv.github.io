"""Phase 827: Hansen accessibility and logsum accessibility.
For opportunities O_j at destinations and generalised costs
C_ij from origins, A_i = sum_j O_j*exp(-beta*C_ij); the logsum
form (1/beta)*log(A_i) is the expected maximum utility of
destination choice in cost units.  An optional threshold adds
cumulative-opportunities accessibility.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def accessibility(it, a):
        if not 3 <= len(a) <= 4:
            raise EvalError(
                "accessibility سه یا چهار ورودی می‌خواهد: "
                "[acc, info] = accessibility(O, C, beta "
                "[, threshold])")
        try:
            opp = np.asarray(H["as_array"](a[0]),
                             dtype=float).ravel()
            cost = np.asarray(H["as_array"](a[1]), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                "accessibility: O و C عددی‌اند") from None
        if opp.size == 0 or not np.all(np.isfinite(opp)) \
                or np.any(opp < 0):
            raise EvalError(
                "accessibility: O فرصت‌های هر مقصد، بردار "
                "نامنفی است")
        if cost.ndim != 2 or cost.shape[1] != opp.size \
                or cost.shape[0] == 0:
            raise EvalError(
                "accessibility: C ماتریس هزینه با سطر به شمار "
                "مبدأها و ستون به شمار مقصدهاست")
        if not np.all(np.isfinite(cost)) or np.any(cost < 0):
            raise EvalError(
                "accessibility: هزینه‌ها نامنفی و متناهی‌اند")
        try:
            beta = float(H["scalar"](a[2]))
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                "accessibility: beta نرخ زوال فاصله است") \
                from None
        if not np.isfinite(beta) or beta <= 0:
            raise EvalError("accessibility: beta عدد مثبت است")
        weights = np.exp(-beta * cost)
        acc = weights @ opp
        with np.errstate(divide="ignore"):
            logsum = np.where(acc > 0, np.log(np.maximum(acc, 1e-300))
                              / beta, -np.inf)
        if len(a) == 4:
            try:
                threshold = float(H["scalar"](a[3]))
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    "accessibility: threshold آستانهٔ هزینه است") \
                    from None
            if not np.isfinite(threshold) or threshold < 0:
                raise EvalError(
                    "accessibility: threshold عدد نامنفی است")
            cumulative = (cost <= threshold) @ opp
        else:
            cumulative = np.full(cost.shape[0], np.nan)
        fields = ["logsum", "cumulative", "totalOpportunities",
                  "bestOrigin"]
        row = {
            "logsum": np.array([logsum]),
            "cumulative": np.array([cumulative]),
            "totalOpportunities": np.array([[float(np.sum(opp))]]),
            "bestOrigin": np.array(
                [[float(int(np.argmax(acc)) + 1)]]),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [np.array([acc]), info])

    help_text = (
        "[acc, info] = accessibility(O, C, beta [, threshold])\n"
        "دسترس‌پذیری هانسن: O(j) فرصت‌های مقصد j (شغل، جمعیت یا "
        "خدمت)، C(i,j) هزینهٔ تعمیم‌یافتهٔ سفر از مبدأ i به مقصد "
        "j و beta نرخ زوال با هزینه است؛ acc(i)=sum_j "
        "O(j)*exp(-beta*C(i,j)) فرصت‌های وزن‌داده‌شده با "
        "دسترس‌پذیری از مبدأ i است. info دسترس‌پذیری لگ‌سامی "
        "log(acc)/beta (مطلوبیت مورد انتظار انتخاب مقصد در واحد "
        "هزینه)، دسترس‌پذیری تجمعی فرصت‌های درون آستانهٔ "
        "اختیاری threshold، مجموع فرصت‌ها و بهترین مبدأ را "
        "می‌دهد؛ بی آستانه، cumulative برابر NaN است.\n"
        "مثال: [acc, info] = accessibility([100 200 50], "
        "[0 10 20; 10 0 10], 0.1, 15)")
    return {"accessibility": (accessibility, help_text, (-1, 2),
                              "جعبه‌ابزار مهندسی صنایع")}
