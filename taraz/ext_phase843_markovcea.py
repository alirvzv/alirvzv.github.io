"""Phase 843: markovcea -- cohort Markov cost-effectiveness.

A cohort moves through health states with transition matrix P
(rows sum to 1).  Each cycle's reward uses the half-cycle
correction (average occupancy at cycle start and end) discounted
at mid-cycle: factor (1+r)^-(t+0.5).  Totals are discounted
cost and QALYs; undiscounted totals and the cohort trace are
reported alongside.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, name):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"markovcea: {name} بردار عددی است") \
                from None
        if arr.size == 0 or min(arr.shape) != 1 \
                or not np.all(np.isfinite(arr)):
            raise EvalError(f"markovcea: {name} بردار ناتهی "
                            "متناهی است")
        return arr.ravel()

    def markovcea(it, a):
        if not 4 <= len(a) <= 6:
            raise EvalError("markovcea چهار تا شش ورودی می‌خواهد: "
                            "[totals, info] = markovcea(P, "
                            "stateCosts, stateUtilities, cycles, "
                            "discountRate, initDist)")
        try:
            P = np.asarray(H["as_array"](a[0]), dtype=float)
        except Exception:
            raise EvalError("markovcea: P ماتریس عددی است") \
                from None
        costs = vec(a[1], "stateCosts")
        utils = vec(a[2], "stateUtilities")
        try:
            cycles = float(H["scalar"](a[3]))
        except Exception:
            raise EvalError("markovcea: cycles اسکالر است") \
                from None
        discount = 0.03
        if len(a) >= 5:
            try:
                discount = float(H["scalar"](a[4]))
            except Exception:
                raise EvalError("markovcea: discountRate اسکالر "
                                "است") from None
        if P.ndim != 2 or P.shape[0] != P.shape[1] \
                or not np.all(np.isfinite(P)):
            raise EvalError("markovcea: P ماتریس مربعی گذار است")
        n_states = P.shape[0]
        if not 2 <= n_states <= 50:
            raise EvalError("markovcea: شمار حالت‌ها میان 2 و 50 "
                            "است")
        if len(costs) != n_states or len(utils) != n_states:
            raise EvalError("markovcea: stateCosts و "
                            "stateUtilities به شمار حالت‌ها عضو "
                            "دارند")
        if np.any(P < -1e-12) or np.any(
                np.abs(P.sum(axis=1) - 1) > 1e-6):
            raise EvalError("markovcea: هر سطر P توزیع احتمال "
                            "است و جمعش 1 می‌شود")
        if cycles != int(cycles) or not 1 <= cycles <= 10000:
            raise EvalError("markovcea: cycles عدد صحیح میان 1 و "
                            "10000 است")
        cycles = int(cycles)
        if not math.isfinite(discount) or discount < 0:
            raise EvalError("markovcea: discountRate نرخ تنزیل "
                            "نامنفی است")
        if len(a) == 6:
            init = vec(a[5], "initDist")
            if len(init) != n_states or np.any(init < 0) \
                    or abs(init.sum() - 1) > 1e-6:
                raise EvalError("markovcea: initDist توزیع آغازین "
                                "کوهورت روی حالت‌هاست")
        else:
            init = np.zeros(n_states)
            init[0] = 1.0
        trace = np.zeros((cycles + 1, n_states))
        trace[0] = init
        for t in range(cycles):
            trace[t + 1] = trace[t] @ P
        total_cost = 0.0
        total_qaly = 0.0
        undisc_cost = 0.0
        undisc_qaly = 0.0
        occupancy = np.zeros(n_states)
        for t in range(cycles):
            avg = 0.5 * (trace[t] + trace[t + 1])
            occupancy += avg
            factor = (1 + discount) ** -(t + 0.5)
            total_cost += factor * float(avg @ costs)
            total_qaly += factor * float(avg @ utils)
            undisc_cost += float(avg @ costs)
            undisc_qaly += float(avg @ utils)
        fields = ["trace", "undiscountedCost",
                  "undiscountedQaly", "finalDist",
                  "meanCyclesInState", "discountRate"]
        row = {
            "trace": trace,
            "undiscountedCost": num(undisc_cost),
            "undiscountedQaly": num(undisc_qaly),
            "finalDist": np.array([trace[-1]]),
            "meanCyclesInState": np.array([occupancy]),
            "discountRate": num(discount),
        }
        info = StructArray(fields, [[row]])
        totals = np.array([[total_cost, total_qaly]])
        return multi_out(it, [totals, info])

    return {
        "markovcea": (
            markovcea,
            "[totals, info] = markovcea(P, stateCosts, "
            "stateUtilities, cycles, discountRate, initDist)\n"
            "هزینه-اثربخشی مارکوفی کوهورت: کوهورت با ماتریس گذار "
            "P میان حالت‌های سلامت می‌چرخد؛ پاداش هر چرخه با "
            "تصحیح نیم‌چرخه (میانگین اشغال آغاز و پایان چرخه) و "
            "تنزیل میانهٔ چرخه با نرخ discountRate (پیش‌فرض 0.03) "
            "حساب می‌شود و آغاز کوهورت initDist است (پیش‌فرض همه "
            "در حالت نخست). totals بردار [هزینهٔ تنزیل‌شده، QALY "
            "تنزیل‌شده] و info رد کوهورت، مجموع‌های بدون تنزیل و "
            "میانگین چرخه در هر حالت را می‌دهد.\n"
            "مثال: [totals, info] = markovcea([0.9 0.08 0.02; "
            "0 0.85 0.15; 0 0 1], [500 4000 0], [0.9 0.6 0], "
            "40, 0.03)",
            (-1, 2), "سلامت و اپیدمیولوژی"),
    }
