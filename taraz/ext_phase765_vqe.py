"""Phase 765: vqe -- variational quantum eigensolver.

Hardware-efficient ansatz (Ry on every qubit, then layers of a
CNOT chain followed by Ry+Rz on every qubit; qubit 1 most
significant) whose parameters minimise <psi|H|psi> by deterministic
multi-start L-BFGS-B with a Nelder-Mead polish (scipy).  The exact
ground energy from dense diagonalisation is reported beside the
variational one, so the gap is never hidden; that also caps the
Hamiltonian at 5 qubits.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def apply_one(state, u, q, n):
        view = state.reshape(1 << q, 2, -1)
        a0 = view[:, 0, :].copy()
        a1 = view[:, 1, :].copy()
        view[:, 0, :] = u[0, 0] * a0 + u[0, 1] * a1
        view[:, 1, :] = u[1, 0] * a0 + u[1, 1] * a1
        return state

    def ry(th):
        c, s = math.cos(th / 2), math.sin(th / 2)
        return np.array([[c, -s], [s, c]], complex)

    def rz(th):
        return np.diag([np.exp(-1j * th / 2), np.exp(1j * th / 2)])

    def vqe(it, a):
        if len(a) not in (1, 2):
            raise EvalError("vqe یک یا دو ورودی می‌خواهد: "
                            "[E, params, info] = vqe(H, layers)")
        try:
            ham = np.asarray(H["as_array"](a[0]), dtype=complex)
        except (EvalError, TypeError, ValueError):
            raise EvalError("vqe: همیلتونی باید ماتریس عددی باشد") \
                from None
        if ham.ndim != 2 or ham.shape[0] != ham.shape[1]:
            raise EvalError("vqe: همیلتونی باید ماتریس مربعی باشد")
        dim = ham.shape[0]
        if dim < 2 or dim > 32 or dim & (dim - 1):
            raise EvalError("vqe: بُعد همیلتونی توان ۲ میان ۲ و ۳۲ "
                            "است (۱ تا ۵ کیوبیت)")
        if not np.all(np.isfinite(ham)):
            raise EvalError("vqe: درایه‌های همیلتونی باید متناهی "
                            "باشند")
        scale = max(1.0, float(np.max(np.abs(ham))))
        if float(np.max(np.abs(ham - ham.conj().T))) > 1e-8 * scale:
            raise EvalError("vqe: همیلتونی باید هرمیتی باشد")
        n = int(round(math.log2(dim)))
        layers = 2
        if len(a) == 2:
            try:
                layers = float(H["scalar"](a[1]))
            except (EvalError, TypeError, ValueError):
                raise EvalError("vqe: شمار لایه عدد صحیح است") \
                    from None
            if layers != int(layers) or not 1 <= layers <= 4:
                raise EvalError("vqe: شمار لایه عدد صحیح میان ۱ و "
                                "۴ است")
            layers = int(layers)
        perms = []
        for q in range(n - 1):
            idx = np.arange(dim)
            cbit = 1 << (n - 1 - q)
            tbit = 1 << (n - 2 - q)
            perms.append(np.where(idx & cbit, idx ^ tbit, idx))

        def ansatz_state(params):
            state = np.zeros(dim, dtype=complex)
            state[0] = 1.0
            k = 0
            for q in range(n):
                state = apply_one(state, ry(params[k]), q, n)
                k += 1
            for _ in range(layers):
                for q in range(n - 1):
                    state = state[perms[q]]
                for q in range(n):
                    state = apply_one(state, ry(params[k]), q, n)
                    k += 1
                    state = apply_one(state, rz(params[k]), q, n)
                    k += 1
            return state

        n_params = n + layers * 2 * n
        evals = [0]

        def energy(params):
            evals[0] += 1
            state = ansatz_state(params)
            return float(np.real(np.vdot(state, ham @ state)))

        from scipy.optimize import minimize
        starts = {1: 4, 2: 6, 3: 4, 4: 3, 5: 2}[n]
        rng = np.random.default_rng(12345)
        best = None
        seeds = [np.zeros(n_params)] + [
            rng.uniform(-math.pi, math.pi, n_params)
            for _ in range(starts)]
        for seed in seeds:
            res = minimize(energy, seed, method="L-BFGS-B",
                           options={"maxiter": 300})
            if best is None or res.fun < best.fun:
                best = res
        polish = minimize(
            energy, best.x, method="Nelder-Mead",
            options={"maxiter": 600 + 100 * n_params,
                     "xatol": 1e-10, "fatol": 1e-13})
        if polish.fun < best.fun:
            best = polish
        state = ansatz_state(best.x)
        exact_vals, exact_vecs = np.linalg.eigh(ham)
        exact = float(exact_vals[0])
        fidelity = float(abs(np.vdot(exact_vecs[:, 0], state)) ** 2)
        fields = ["state", "exactEnergy", "error", "nQubits",
                  "nParams", "layers", "evaluations",
                  "groundFidelity"]
        row = {
            "state": state.reshape(dim, 1),
            "exactEnergy": num(exact),
            "error": num(max(0.0, float(best.fun) - exact)),
            "nQubits": num(n),
            "nParams": num(n_params),
            "layers": num(layers),
            "evaluations": num(evals[0]),
            "groundFidelity": num(min(1.0, fidelity)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(float(best.fun)),
                              np.asarray(best.x, dtype=float)
                              .reshape(1, n_params), info])

    return {"vqe": (
        vqe,
        "[E, params, info] = vqe(H, layers)\n"
        "حل‌کنندهٔ ویژه‌مقدار وردشی کوانتومی: آنزاتس سخت‌افزاری "
        "(Ry روی هر کیوبیت، سپس لایه‌هایی از زنجیرهٔ CNOT و "
        "Ry+Rz) که پارامترهایش با بهینه‌سازی چندآغازهٔ قطعی "
        "L-BFGS-B و پرداخت Nelder-Mead امید ریاضی همیلتونی هرمیتی "
        "H را کمینه می‌کند. layers پیش‌فرض ۲ است و H تا ۵ کیوبیت "
        "(بُعد ۳۲) می‌گیرد. info حالت بهینه، انرژی دقیق زمین از "
        "قطری‌سازی، شکاف وردشی، شمار پارامتر و ارزیابی و وفاداری "
        "به حالت زمین دقیق را می‌دهد تا شکاف هرگز پنهان نماند.\n"
        "مثال: [E, params, info] = vqe([0 1; 1 0])",
        (-1, 3), "کوانتوم و کدگذاری")}
