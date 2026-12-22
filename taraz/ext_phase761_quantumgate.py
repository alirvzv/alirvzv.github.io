"""Phase 761: quantumgate -- standard quantum gate matrices.

One-, two- and three-qubit gates in the computational basis with
qubit 1 the most significant: identity, Pauli X/Y/Z, Hadamard,
phase S/T and their adjoints, sqrt(X), rotations Rx/Ry/Rz, phase
P/U1, U2, U3, controlled NOT/Y/Z/H/phase, SWAP, iSWAP, Toffoli
(CCX), controlled-Z on three qubits (CCZ) and Fredkin (CSWAP).
Every matrix is checked unitary before it is returned.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    sq = 1.0 / math.sqrt(2.0)
    fixed = {
        "i": ("I", 1, np.eye(2)),
        "id": ("I", 1, np.eye(2)),
        "identity": ("I", 1, np.eye(2)),
        "x": ("X", 1, np.array([[0, 1], [1, 0]], complex)),
        "y": ("Y", 1, np.array([[0, -1j], [1j, 0]], complex)),
        "z": ("Z", 1, np.diag([1.0, -1.0]).astype(complex)),
        "h": ("H", 1, sq * np.array([[1, 1], [1, -1]], complex)),
        "s": ("S", 1, np.diag([1.0, 1j])),
        "sdg": ("Sdg", 1, np.diag([1.0, -1j])),
        "sdagger": ("Sdg", 1, np.diag([1.0, -1j])),
        "t": ("T", 1, np.diag([1.0, np.exp(1j * math.pi / 4)])),
        "tdg": ("Tdg", 1, np.diag([1.0, np.exp(-1j * math.pi / 4)])),
        "tdagger": ("Tdg", 1, np.diag([1.0, np.exp(-1j * math.pi / 4)])),
        "sx": ("SX", 1, 0.5 * np.array([[1 + 1j, 1 - 1j],
                                        [1 - 1j, 1 + 1j]], complex)),
        "sqrtx": ("SX", 1, 0.5 * np.array([[1 + 1j, 1 - 1j],
                                           [1 - 1j, 1 + 1j]], complex)),
    }

    def controlled(u):
        out = np.eye(2 * len(u), dtype=complex)
        out[len(u):, len(u):] = u
        return out

    def swap():
        u = np.eye(4, dtype=complex)
        u[[1, 2]] = u[[2, 1]]
        return u

    def iswap():
        u = np.eye(4, dtype=complex)
        u[1, 1] = u[2, 2] = 0.0
        u[1, 2] = u[2, 1] = 1j
        return u

    def perm_gate(nq, mapping):
        dim = 1 << nq
        u = np.zeros((dim, dim), complex)
        for col in range(dim):
            u[mapping(col), col] = 1.0
        return u

    two_fixed = {
        "cx": ("CX", controlled(fixed["x"][2])),
        "cnot": ("CX", controlled(fixed["x"][2])),
        "cy": ("CY", controlled(fixed["y"][2])),
        "cz": ("CZ", controlled(fixed["z"][2])),
        "ch": ("CH", controlled(fixed["h"][2])),
        "swap": ("SWAP", swap()),
        "iswap": ("iSWAP", iswap()),
    }
    three_fixed = {
        "ccx": ("CCX", perm_gate(
            3, lambda c: c ^ 1 if c >> 1 == 0b11 else c)),
        "toffoli": ("CCX", perm_gate(
            3, lambda c: c ^ 1 if c >> 1 == 0b11 else c)),
        "ccz": ("CCZ", np.diag([1.0] * 7 + [-1.0]).astype(complex)),
        "cswap": ("CSWAP", perm_gate(
            3, lambda c: ((c & 0b100) | ((c & 1) << 1) | ((c >> 1) & 1))
            if c & 0b100 else c)),
        "fredkin": ("CSWAP", perm_gate(
            3, lambda c: ((c & 0b100) | ((c & 1) << 1) | ((c >> 1) & 1))
            if c & 0b100 else c)),
    }

    def angles(a, count, canon):
        if len(a) != 1 + count:
            raise EvalError(
                f"quantumgate: دروازهٔ {canon} دقیقاً {count} زاویه "
                "می‌خواهد")
        out = []
        for v in a[1:]:
            try:
                x = float(H["scalar"](v))
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    "quantumgate: زاویه‌ها باید عدد اسکالر حقیقی "
                    "باشند") from None
            if not math.isfinite(x):
                raise EvalError("quantumgate: زاویه باید متناهی باشد")
            out.append(x)
        return out

    def quantumgate(it, a):
        if not 1 <= len(a) <= 4:
            raise EvalError("quantumgate یک تا چهار ورودی می‌خواهد: "
                            "U = quantumgate('H') یا "
                            "U = quantumgate('Rx', pi/2)")
        name = H["text_of"](a[0])
        if name is None:
            raise EvalError("quantumgate: نام دروازه باید رشته باشد")
        key = name.strip().lower().replace("-", "").replace("_", "") \
            .replace(" ", "")
        if key in fixed:
            canon, nq, u = fixed[key]
            if len(a) != 1:
                raise EvalError(
                    f"quantumgate: دروازهٔ {canon} زاویه نمی‌گیرد")
            u = np.array(u, dtype=complex)
        elif key in two_fixed:
            canon, u = two_fixed[key]
            nq = 2
            if len(a) != 1:
                raise EvalError(
                    f"quantumgate: دروازهٔ {canon} زاویه نمی‌گیرد")
            u = np.array(u, dtype=complex)
        elif key in three_fixed:
            canon, u = three_fixed[key]
            nq = 3
            if len(a) != 1:
                raise EvalError(
                    f"quantumgate: دروازهٔ {canon} زاویه نمی‌گیرد")
            u = np.array(u, dtype=complex)
        elif key in ("rx", "ry", "rz"):
            (th,) = angles(a, 1, key.upper())
            c, s = math.cos(th / 2), math.sin(th / 2)
            if key == "rx":
                u = np.array([[c, -1j * s], [-1j * s, c]], complex)
            elif key == "ry":
                u = np.array([[c, -s], [s, c]], complex)
            else:
                u = np.diag([np.exp(-1j * th / 2),
                             np.exp(1j * th / 2)])
            canon, nq = key.upper(), 1
        elif key in ("p", "phase", "u1"):
            (th,) = angles(a, 1, "P")
            u = np.diag([1.0, np.exp(1j * th)])
            canon, nq = "P", 1
        elif key == "u2":
            phi, lam = angles(a, 2, "U2")
            u = sq * np.array(
                [[1, -np.exp(1j * lam)],
                 [np.exp(1j * phi), np.exp(1j * (phi + lam))]],
                complex)
            canon, nq = "U2", 1
        elif key == "u3":
            th, phi, lam = angles(a, 3, "U3")
            c, s = math.cos(th / 2), math.sin(th / 2)
            u = np.array(
                [[c, -np.exp(1j * lam) * s],
                 [np.exp(1j * phi) * s,
                  np.exp(1j * (phi + lam)) * c]], complex)
            canon, nq = "U3", 1
        elif key in ("cp", "cphase"):
            (th,) = angles(a, 1, "CP")
            u = np.diag([1.0, 1.0, 1.0, np.exp(1j * th)])
            canon, nq = "CP", 2
        elif key in ("crx", "cry", "crz"):
            (th,) = angles(a, 1, "C" + key[1:].upper())
            c, s = math.cos(th / 2), math.sin(th / 2)
            if key == "crx":
                inner = np.array([[c, -1j * s], [-1j * s, c]], complex)
            elif key == "cry":
                inner = np.array([[c, -s], [s, c]], complex)
            else:
                inner = np.diag([np.exp(-1j * th / 2),
                                 np.exp(1j * th / 2)])
            u = controlled(inner)
            canon, nq = "C" + key[1:].upper(), 2
        else:
            raise EvalError(
                "quantumgate: نام دروازه ناشناخته است؛ نام‌های "
                "شناخته‌شده: I X Y Z H S T Sdg Tdg SX Rx Ry Rz P U2 "
                "U3 CX CY CZ CH SWAP iSWAP CP CRx CRy CRz CCX CCZ "
                "CSWAP")
        dim = 1 << nq
        err = float(np.max(np.abs(u.conj().T @ u - np.eye(dim))))
        if err > 1e-12:
            raise EvalError("quantumgate: خطای درونی؛ ماتریس یکانی "
                            "نشد")
        fields = ["name", "nQubits", "dimension", "determinant",
                  "trace", "isUnitary", "unitarityError"]
        row = {
            "name": canon,
            "nQubits": num(nq),
            "dimension": num(dim),
            "determinant": np.array([[complex(np.linalg.det(u))]]),
            "trace": np.array([[complex(np.trace(u))]]),
            "isUnitary": H["logical_scalar"](True),
            "unitarityError": num(err),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [u, info])

    return {"quantumgate": (
        quantumgate,
        "[U, info] = quantumgate(name, angles...)\n"
        "ماتریس دروازهٔ کوانتومی در پایهٔ محاسباتی (کیوبیت ۱ "
        "پرارزش‌ترین است): I X Y Z H S T Sdg Tdg SX و چرخش‌های "
        "Rx Ry Rz و P و U2 و U3 و دروازه‌های دوکیوبیتی CX CY CZ CH "
        "SWAP iSWAP CP CRx CRy CRz و سه‌کیوبیتی CCX (تافولی) و CCZ "
        "و CSWAP (فردکین). زاویه‌ها رادیان‌اند و info نام متعارف، "
        "شمار کیوبیت، دترمینان، رد و خطای یکانی‌بودن را می‌دهد.\n"
        "مثال: [U, info] = quantumgate('Rx', pi/2)",
        (-1, 2), "کوانتوم و کدگذاری")}
