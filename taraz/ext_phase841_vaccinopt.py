"""Phase 841: vaccinopt -- vaccine allocation across risk groups.

Deaths averted in group i from x doses:
  B_i(x) = pop_i * risk_i * (1 - exp(-efficacy * x / pop_i))
concave in x (diminishing returns as coverage saturates), so
greedy allocation by marginal benefit is exactly optimal for
integer doses.  A heap keeps it O(doses log groups); doses are
capped per group at its population.
"""
import heapq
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
            raise EvalError(f"vaccinopt: {name} بردار عددی است") \
                from None
        if arr.size == 0 or min(arr.shape) != 1 \
                or not np.all(np.isfinite(arr)):
            raise EvalError(f"vaccinopt: {name} بردار ناتهی "
                            "متناهی است")
        return arr.ravel()

    def vaccinopt(it, a):
        if not 3 <= len(a) <= 4:
            raise EvalError("vaccinopt سه یا چهار ورودی می‌خواهد: "
                            "[alloc, info] = vaccinopt(population, "
                            "risk, doses, efficacy)")
        pop = vec(a[0], "population")
        risk = vec(a[1], "risk")
        try:
            doses = float(H["scalar"](a[2]))
        except Exception:
            raise EvalError("vaccinopt: doses اسکالر است") \
                from None
        efficacy = 0.9
        if len(a) == 4:
            try:
                efficacy = float(H["scalar"](a[3]))
            except Exception:
                raise EvalError("vaccinopt: efficacy اسکالر است") \
                    from None
        if len(pop) != len(risk):
            raise EvalError("vaccinopt: population و risk هم‌طول "
                            "اند (یک عضو برای هر گروه)")
        if np.any(pop <= 0) or np.any(pop != np.floor(pop)):
            raise EvalError("vaccinopt: population شمار افراد هر "
                            "گروه و عدد صحیح مثبت است")
        if np.any(risk < 0) or np.any(risk > 1):
            raise EvalError("vaccinopt: risk احتمال مرگ بدون "
                            "واکسن در افق برنامه، میان 0 و 1 است")
        if doses != int(doses) or not 0 <= doses <= 2000000:
            raise EvalError("vaccinopt: doses عدد صحیح میان 0 و "
                            "2000000 است")
        doses = int(doses)
        if not 0 < efficacy <= 1:
            raise EvalError("vaccinopt: efficacy اثربخشی واکسن "
                            "میان 0 و 1 است")
        pop = pop.astype(int)
        alloc = np.zeros(len(pop), dtype=int)

        def benefit(i, x):
            return pop[i] * risk[i] * (
                1 - math.exp(-efficacy * x / pop[i]))

        def marginal(i):
            if alloc[i] >= pop[i]:
                return -1.0
            return benefit(i, alloc[i] + 1) - benefit(i, alloc[i])

        heap = [(-marginal(i), i) for i in range(len(pop))]
        heapq.heapify(heap)
        remaining = doses
        last_marginal = 0.0
        while remaining > 0 and heap:
            neg_m, i = heapq.heappop(heap)
            if -neg_m <= 0:
                break
            alloc[i] += 1
            remaining -= 1
            last_marginal = -neg_m
            heapq.heappush(heap, (-marginal(i), i))
        by_group = np.array([benefit(i, alloc[i])
                             for i in range(len(pop))])
        fields = ["deathsAverted", "benefitByGroup", "coverage",
                  "unallocated", "lastMarginal"]
        row = {
            "deathsAverted": num(by_group.sum()),
            "benefitByGroup": np.array([by_group]),
            "coverage": np.array([alloc / pop]),
            "unallocated": num(remaining),
            "lastMarginal": num(last_marginal),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [np.array([alloc], dtype=float), info])

    return {
        "vaccinopt": (
            vaccinopt,
            "[alloc, info] = vaccinopt(population, risk, doses, "
            "efficacy)\n"
            "بهینه‌سازی تخصیص واکسن میان گروه‌های خطر: مرگ "
            "پیشگیری‌شده در گروه i با x دوز برابر "
            "pop*risk*(1-exp(-efficacy*x/pop)) است (بازده نزولی "
            "با اشباع پوشش) و تخصیص حریصانه برحسب سود نهایی، "
            "برای دوزهای صحیح دقیقاً بهینه است. efficacy پیش‌فرض "
            "0.9 است و تخصیص هر گروه از جمعیتش بیشتر نمی‌شود. "
            "info مرگ پیشگیری‌شدهٔ کل و هر گروه، پوشش هر گروه و "
            "دوز تخصیص‌نیافته را می‌دهد.\n"
            "مثال: [alloc, info] = vaccinopt([100000 50000 20000], "
            "[0.001 0.01 0.05], 30000, 0.9)",
            (-1, 2), "سلامت و اپیدمیولوژی"),
    }
