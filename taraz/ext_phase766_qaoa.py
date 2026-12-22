"""Phase 766: qaoa -- quantum approximate optimisation for MaxCut.

Exact state-vector QAOA: cost phase exp(-i*gamma*C(z)) with C the
cut weight, mixer exp(-i*beta*sum X), p layers, angles optimised
by deterministic multi-start Nelder-Mead (scipy).  The brute-force
optimum over all 2^n cuts is reported beside the expected cut, so
the approximation ratio is exact, never estimated.  n <= 10.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def apply_one(state, u, q):
        view = state.reshape(1 << q, 2, -1)
        a0 = view[:, 0, :].copy()
        a1 = view[:, 1, :].copy()
        view[:, 0, :] = u[0, 0] * a0 + u[0, 1] * a1
        view[:, 1, :] = u[1, 0] * a0 + u[1, 1] * a1
        return state

    def qaoa(it, a):
        if len(a) not in (1, 2):
            raise EvalError("qaoa یک یا دو ورودی می‌خواهد: "
                            "[cut, x, info] = qaoa(W, p)")
        try:
            w = np.asarray(H["as_array"](a[0]), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError("qaoa: ماتریس وزن یال‌ها باید عددی "
                            "باشد") from None
        if w.ndim != 2 or w.shape[0] != w.shape[1]:
            raise EvalError("qaoa: ماتریس وزن باید مربعی باشد")
        n = w.shape[0]
        if not 2 <= n <= 10:
            raise EvalError("qaoa: شمار گره میان ۲ و ۱۰ است")
        if not np.all(np.isfinite(w)):
            raise EvalError("qaoa: وزن‌ها باید متناهی باشند")
        if np.max(np.abs(w - w.T)) > 1e-10 * max(1.0, np.max(w)):
            raise EvalError("qaoa: ماتریس وزن باید متقارن باشد")
        if np.max(np.abs(np.diag(w))) > 0:
            raise EvalError("qaoa: قطر ماتریس وزن (حلقهٔ خودی) "
                            "باید صفر باشد")
        if np.min(w) < 0:
            raise EvalError("qaoa: وزن یال‌ها نامنفی است")
        p = 1
        if len(a) == 2:
            try:
                p = float(H["scalar"](a[1]))
            except (EvalError, TypeError, ValueError):
                raise EvalError("qaoa: شمار لایه عدد صحیح است") \
                    from None
            if p != int(p) or not 1 <= p <= 4:
                raise EvalError("qaoa: شمار لایه عدد صحیح میان ۱ "
                                "و ۴ است")
            p = int(p)
        dim = 1 << n
        cuts = np.zeros(dim)
        for z in range(dim):
            bits = [(z >> (n - 1 - i)) & 1 for i in range(n)]
            cuts[z] = sum(w[i, j] for i in range(n)
                          for j in range(i + 1, n)
                          if bits[i] != bits[j])
        optimal = float(np.max(cuts))

        def run_state(params):
            gamma, beta = params[:p], params[p:]
            state = np.full(dim, 1.0 / math.sqrt(dim),
                            dtype=complex)
            for layer in range(p):
                state = state * np.exp(-1j * gamma[layer] * cuts)
                c = math.cos(beta[layer])
                s = -1j * math.sin(beta[layer])
                mixer = np.array([[c, s], [s, c]], complex)
                for q in range(n):
                    state = apply_one(state, mixer, q)
            return state

        def neg_expected(params):
            state = run_state(params)
            return -float(np.sum(np.abs(state) ** 2 * cuts))

        from scipy.optimize import minimize
        if p == 1:
            seeds = [[g, b] for g in np.linspace(0.2, math.pi, 4)
                     for b in np.linspace(0.1, math.pi / 2, 3)]
        else:
            rng = np.random.default_rng(20261222)
            seeds = [rng.uniform(0, math.pi, 2 * p)
                     for _ in range(12)]
        best = None
        for seed in seeds:
            res = minimize(neg_expected, np.asarray(seed, float),
                           method="Nelder-Mead",
                           options={"maxiter": 1500,
                                    "xatol": 1e-10,
                                    "fatol": 1e-13})
            if best is None or res.fun < best.fun:
                best = res
        state = run_state(best.x)
        prob = np.abs(state) ** 2
        expected = float(np.sum(prob * cuts))
        best_idx = int(np.argmax(prob))
        bits = np.array([[(best_idx >> (n - 1 - i)) & 1
                          for i in range(n)]], dtype=float)
        fields = ["optimalCut", "approxRatio", "bestCut",
                  "bestProb", "gamma", "beta", "probabilities",
                  "state", "nNodes", "layers"]
        row = {
            "optimalCut": num(optimal),
            "approxRatio": num(expected / optimal
                               if optimal > 0 else 1.0),
            "bestCut": num(float(cuts[best_idx])),
            "bestProb": num(float(prob[best_idx])),
            "gamma": np.asarray(best.x[:p], float).reshape(1, p),
            "beta": np.asarray(best.x[p:], float).reshape(1, p),
            "probabilities": prob.reshape(dim, 1),
            "state": state.reshape(dim, 1),
            "nNodes": num(n),
            "layers": num(p),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(expected), bits, info])

    return {"qaoa": (
        qaoa,
        "[cut, x, info] = qaoa(W, p)\n"
        "بهینه‌سازی تقریبی کوانتومی برای برش بیشینه (MaxCut) روی "
        "گراف وزن‌دار با ماتریس مجاورت متقارن W (۲ تا ۱۰ گره): "
        "p لایهٔ فاز هزینه exp(-i*gamma*C) و آمیزه‌گر "
        "exp(-i*beta*sum X) با شبیه‌سازی دقیق بردار حالت و "
        "بهینه‌سازی چندآغازهٔ قطعی زاویه‌ها؛ p پیش‌فرض ۱ است. "
        "cut برش مورد انتظار، x محتمل‌ترین رشتهٔ بیت و info برش "
        "بهینهٔ دقیق از جست‌وجوی کامل، نسبت تقریب، زاویه‌ها و "
        "توزیع احتمال کامل را می‌دهد.\n"
        "مثال: [cut, x, info] = qaoa([0 1 1; 1 0 1; 1 1 0], 1)",
        (-1, 3), "کوانتوم و کدگذاری")}
