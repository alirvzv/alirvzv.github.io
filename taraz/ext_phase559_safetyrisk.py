"""Phase 559: safetyrisk -- event-tree risk quantification.

An initiating-event frequency and the failure probabilities of n
independent safety functions (barriers) enumerate all 2^n paths;
path k (1-based) has barrier i failed iff bit (n-i) of k-1 is set,
so consequences are ordered all-success first, all-failure last.
Expected loss rate = initiating frequency * sum(pathProb * cons).
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, what):
        a = H["as_array"](v) if not isinstance(v, str) else None
        if a is None or not isinstance(a, np.ndarray) \
                or np.iscomplexobj(a) or a.size == 0 \
                or min(a.shape) != 1:
            raise EvalError(
                f"safetyrisk: {what} باید بردار حقیقی باشد")
        x = np.asarray(a, dtype=float).ravel()
        if not np.all(np.isfinite(x)):
            raise EvalError(f"safetyrisk: {what} باید متناهی باشد")
        return x

    def safetyrisk(it, a):
        if len(a) != 3:
            raise EvalError(
                "safetyrisk سه ورودی می‌خواهد: "
                "[risk, info] = safetyrisk(initFreq, failProbs, "
                "consequences)")
        init = vec(a[0], "بسامد رویداد آغازین")
        if init.size != 1:
            raise EvalError("safetyrisk: بسامد آغازین اسکالر است")
        init = float(init[0])
        fail = vec(a[1], "احتمال شکست موانع")
        cons = vec(a[2], "پیامد هر مسیر")
        n = len(fail)
        if init < 0:
            raise EvalError("safetyrisk: بسامد آغازین نامنفی است")
        if n > 16:
            raise EvalError(
                "safetyrisk: حداکثر 16 مانع (65536 مسیر) پشتیبانی می‌شود")
        if np.any((fail < 0) | (fail > 1)):
            raise EvalError(
                "safetyrisk: احتمال شکست هر مانع میان صفر و یک است")
        if len(cons) != 2 ** n:
            raise EvalError(
                f"safetyrisk: consequences باید 2^n = {2 ** n} عضو "
                "داشته باشد، از همه‌موفق تا همه‌شکست")
        if np.any(cons < 0):
            raise EvalError("safetyrisk: پیامدها نامنفی‌اند")

        paths = 2 ** n
        probs = np.ones(paths)
        for k in range(paths):
            for i in range(n):
                failed = (k >> (n - 1 - i)) & 1
                probs[k] *= fail[i] if failed else 1 - fail[i]
        path_risk = init * probs * cons
        risk = float(np.sum(path_risk))
        worst = int(np.argmax(path_risk)) + 1
        fields = ["expectedLossRate", "pathProbs", "pathFreqs",
                  "pathRisks", "probAnyFailure", "probAllFail",
                  "worstPath", "worstPathRisk", "expectedConsPerEvent"]
        row = {
            "expectedLossRate": num(risk),
            "pathProbs": probs.reshape(1, -1),
            "pathFreqs": (init * probs).reshape(1, -1),
            "pathRisks": path_risk.reshape(1, -1),
            "probAnyFailure": num(1 - float(np.prod(1 - fail))),
            "probAllFail": num(float(np.prod(fail))),
            "worstPath": num(worst),
            "worstPathRisk": num(path_risk[worst - 1]),
            "expectedConsPerEvent": num(float(np.sum(probs * cons))),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(risk), info])

    return {"safetyrisk": (
        safetyrisk,
        "[risk, info] = safetyrisk(initFreq, failProbs, consequences)\n"
        "ریسک ایمنی با درخت رویداد: initFreq بسامد رویداد آغازین و "
        "failProbs احتمال شکست هر مانع ایمنی مستقل است؛ هر 2^n مسیر "
        "شمرده می‌شود و consequences پیامد هر مسیر به ترتیب از "
        "همه‌موفق تا همه‌شکست است (مانع نخست پرارزش‌ترین بیت مسیر). "
        "risk نرخ زیان مورد انتظار = initFreq ضربدر مجموع "
        "احتمال مسیر در پیامد آن است و info احتمال و بسامد و ریسک "
        "هر مسیر، احتمال شکست دست‌کم یک مانع و همهٔ موانع و بدترین "
        "مسیر را می‌دهد.\n"
        "مثال: [risk, info] = safetyrisk(0.1, [0.1 0.2], "
        "[0 10 100 1000])",
        (3, 2), "جعبه‌ابزار مهندسی صنایع")}
