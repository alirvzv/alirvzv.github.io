"""Phase 767: teleportation -- quantum teleportation protocol.

Full three-qubit state-vector simulation: Bell pair on qubits
2-3, CNOT from the input qubit 1 to qubit 2, Hadamard on qubit 1,
measurement of qubits 1-2 (all four branches computed exactly,
each with probability 1/4), and the X/Z corrections on qubit 3.
The corrected branch states are returned so the identity of every
branch with the input can be checked, not just one lucky outcome.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def teleportation(it, a):
        if len(a) not in (1, 2):
            raise EvalError("teleportation یک یا دو ورودی می‌خواهد: "
                            "[psiOut, info] = teleportation(psi, "
                            "outcome)")
        try:
            arr = np.asarray(H["as_array"](a[0]), dtype=complex)
        except (EvalError, TypeError, ValueError):
            raise EvalError("teleportation: حالت ورودی بردار عددی "
                            "دو عضوی است") from None
        if arr.size != 2 or min(arr.shape) != 1:
            raise EvalError("teleportation: حالت ورودی بردار دو "
                            "عضوی [alpha; beta] است")
        psi = arr.reshape(2)
        if not np.all(np.isfinite(psi)):
            raise EvalError("teleportation: دامنه‌ها باید متناهی "
                            "باشند")
        norm = float(np.linalg.norm(psi))
        if abs(norm - 1.0) > 1e-8:
            raise EvalError("teleportation: حالت ورودی باید "
                            "بهنجار باشد (|alpha|^2+|beta|^2=1)")
        outcome = 1
        if len(a) == 2:
            try:
                outcome = float(H["scalar"](a[1]))
            except (EvalError, TypeError, ValueError):
                raise EvalError("teleportation: پیامد اندازه‌گیری "
                                "عدد صحیح ۱ تا ۴ است") from None
            if outcome != int(outcome) or not 1 <= outcome <= 4:
                raise EvalError("teleportation: پیامد اندازه‌گیری "
                                "عدد صحیح ۱ تا ۴ است "
                                "(۱ یعنی بیت‌های ۰۰)")
            outcome = int(outcome)
        # Qubits (input, bellA, bellB); index bits q1 q2 q3.
        bell = np.zeros(4, dtype=complex)
        bell[0] = bell[3] = 1.0 / math.sqrt(2.0)
        state = np.kron(psi, bell)
        # CNOT q1 -> q2.
        nxt = np.zeros(8, dtype=complex)
        for idx in range(8):
            dest = idx ^ 0b010 if idx & 0b100 else idx
            nxt[dest] += state[idx]
        state = nxt
        # Hadamard on q1.
        nxt = np.zeros(8, dtype=complex)
        s = 1.0 / math.sqrt(2.0)
        for idx in range(8):
            base = idx & 0b011
            sign = -1.0 if idx & 0b100 else 1.0
            nxt[base] += s * state[idx]
            nxt[base | 0b100] += sign * s * state[idx]
        state = nxt
        x_gate = np.array([[0, 1], [1, 0]], complex)
        z_gate = np.diag([1.0, -1.0]).astype(complex)
        probs = []
        branches = np.zeros((2, 4), dtype=complex)
        raw = np.zeros((2, 4), dtype=complex)
        for m1 in (0, 1):
            for m2 in (0, 1):
                col = 2 * m1 + m2
                vec = np.array([state[(m1 << 2) | (m2 << 1)],
                                state[(m1 << 2) | (m2 << 1) | 1]])
                p = float(np.sum(np.abs(vec) ** 2))
                probs.append(p)
                unit = vec / math.sqrt(p)
                raw[:, col] = unit
                corrected = unit
                if m2:
                    corrected = x_gate @ corrected
                if m1:
                    corrected = z_gate @ corrected
                branches[:, col] = corrected
        chosen = branches[:, outcome - 1]
        fidelity = float(abs(np.vdot(psi, chosen)) ** 2)
        fields = ["probabilities", "branchStates", "rawStates",
                  "outcome", "fidelity", "correction"]
        row = {
            "probabilities": np.array([probs], dtype=float),
            "branchStates": branches,
            "rawStates": raw,
            "outcome": num(outcome),
            "fidelity": num(fidelity),
            "correction": ("I" if outcome == 1 else
                           "X" if outcome == 2 else
                           "Z" if outcome == 3 else "ZX"),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [chosen.reshape(2, 1), info])

    return {"teleportation": (
        teleportation,
        "[psiOut, info] = teleportation(psi, outcome)\n"
        "انتقال کوانتومی حالت تک‌کیوبیتی بهنجار psi با شبیه‌سازی "
        "کامل سه کیوبیت: جفت بل، CNOT و هادامارد، اندازه‌گیری دو "
        "کیوبیت نخست و اصلاح X و Z روی کیوبیت سوم. outcome پیامد "
        "اندازه‌گیری از ۱ تا ۴ است (۱ یعنی بیت‌های ۰۰، ۲ یعنی ۰۱ "
        "با اصلاح X، ۳ یعنی ۱۰ با اصلاح Z و ۴ یعنی ۱۱ با اصلاح "
        "ZX) و پیش‌فرض ۱ است. info احتمال هر چهار پیامد (هر یک "
        "۱/۴)، حالت اصلاح‌شده و خام هر چهار شاخه و وفاداری خروجی "
        "به ورودی را می‌دهد.\n"
        "مثال: [psiOut, info] = teleportation([0.6; 0.8], 4)",
        (-1, 2), "کوانتوم و کدگذاری")}
