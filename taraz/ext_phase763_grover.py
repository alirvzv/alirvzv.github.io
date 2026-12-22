"""Phase 763: grover -- Grover amplitude amplification.

Exact state-vector simulation: uniform superposition, phase oracle
on the marked basis states (given 1-based, MATLAB style), and the
diffusion reflection about the mean.  The default iteration count
is the optimal floor(pi/4 * sqrt(N/M)); the theoretical success
probability sin^2((2k+1)*asin(sqrt(M/N))) is reported beside the
simulated one so the two can be checked against each other.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def grover(it, a):
        if len(a) not in (2, 3):
            raise EvalError("grover دو یا سه ورودی می‌خواهد: "
                            "[psi, p, info] = grover(n, marked, "
                            "iterations)")
        try:
            n = float(H["scalar"](a[0]))
        except (EvalError, TypeError, ValueError):
            raise EvalError("grover: شمار کیوبیت باید عدد صحیح "
                            "باشد") from None
        if n != int(n) or not 1 <= n <= 12:
            raise EvalError("grover: شمار کیوبیت عدد صحیح میان ۱ "
                            "و ۱۲ است")
        n = int(n)
        dim = 1 << n
        try:
            marked_arr = np.asarray(H["as_array"](a[1]), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError("grover: حالت‌های نشانه بردار عددی "
                            "اندیس‌های ۱-مبنا هستند") from None
        if marked_arr.size == 0 or min(marked_arr.shape) != 1:
            raise EvalError("grover: دست‌کم یک حالت نشانه لازم است")
        marked = []
        for v in marked_arr.ravel():
            if not math.isfinite(v) or v != int(v) \
                    or not 1 <= v <= dim:
                raise EvalError(
                    f"grover: اندیس نشانه عدد صحیح میان ۱ و {dim} "
                    "است (۱-مبنا)")
            marked.append(int(v) - 1)
        if len(set(marked)) != len(marked):
            raise EvalError("grover: اندیس‌های نشانه تکراری‌اند")
        m = len(marked)
        optimal = int(math.floor(math.pi / 4.0
                                 * math.sqrt(dim / m)))
        if len(a) == 3:
            try:
                k = float(H["scalar"](a[2]))
            except (EvalError, TypeError, ValueError):
                raise EvalError("grover: شمار تکرار عدد صحیح "
                                "نامنفی است") from None
            if k != int(k) or not 0 <= k <= 10000:
                raise EvalError("grover: شمار تکرار عدد صحیح میان "
                                "۰ و ۱۰۰۰۰ است")
            k = int(k)
        else:
            k = optimal
        state = np.full(dim, 1.0 / math.sqrt(dim), dtype=complex)
        mask = np.zeros(dim, dtype=bool)
        mask[marked] = True
        for _ in range(k):
            state[mask] *= -1.0
            state = 2.0 * np.mean(state) - state
        prob = np.abs(state) ** 2
        theta = math.asin(math.sqrt(m / dim))
        theoretical = math.sin((2 * k + 1) * theta) ** 2
        fields = ["nQubits", "dimension", "nMarked", "iterations",
                  "optimalIterations", "successProb",
                  "theoreticalProb", "theta"]
        row = {
            "nQubits": num(n),
            "dimension": num(dim),
            "nMarked": num(m),
            "iterations": num(k),
            "optimalIterations": num(optimal),
            "successProb": num(float(np.sum(prob[mask]))),
            "theoreticalProb": num(theoretical),
            "theta": num(theta),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [state.reshape(dim, 1),
                              prob.reshape(dim, 1), info])

    return {"grover": (
        grover,
        "[psi, p, info] = grover(n, marked, iterations)\n"
        "جست‌وجوی گروور روی n کیوبیت با شبیه‌سازی دقیق بردار حالت: "
        "برهم‌نهی یکنواخت، اوراکل فازی روی حالت‌های نشانه و پخش "
        "(بازتاب حول میانگین). اندیس‌های marked یک‌مبنا هستند "
        "(۱ تا ۲ به توان n) و شمار تکرار پیش‌فرض بهینهٔ "
        "floor(pi/4*sqrt(N/M)) است. psi حالت نهایی، p احتمال هر "
        "حالت پایه و info احتمال موفقیت شبیه‌سازی‌شده و نظری "
        "sin^2((2k+1)*asin(sqrt(M/N))) را می‌دهد.\n"
        "مثال: [psi, p, info] = grover(3, 8)",
        (-1, 3), "کوانتوم و کدگذاری")}
