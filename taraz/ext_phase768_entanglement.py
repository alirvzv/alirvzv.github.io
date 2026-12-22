"""Phase 768: entanglement -- bipartite entanglement measures.

Pure states (vector, subsystem dimensions given or split evenly):
Schmidt coefficients by SVD, von Neumann entropy of either
reduction in bits, Schmidt rank, and for two qubits concurrence
and negativity.  Mixed two-qubit states (4x4 density matrix):
Wootters concurrence, negativity from the partial transpose, and
the reduced entropy/purity.  Qubit 1 is most significant, so the
reshape for the Schmidt split is row-major over (dA, dB).
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def entropy_bits(rho):
        vals = np.linalg.eigvalsh((rho + rho.conj().T) / 2)
        vals = vals[vals > 1e-15]
        return float(-np.sum(vals * np.log2(vals)))

    def partial_transpose_b(rho):
        # 4x4, transpose the second qubit: (a,b;a',b') -> (a,b';a',b)
        out = np.zeros((4, 4), dtype=complex)
        for a1 in range(2):
            for b1 in range(2):
                for a2 in range(2):
                    for b2 in range(2):
                        out[2 * a1 + b2, 2 * a2 + b1] = \
                            rho[2 * a1 + b1, 2 * a2 + b2]
        return out

    def concurrence_rho(rho):
        y = np.array([[0, -1j], [1j, 0]], complex)
        yy = np.kron(y, y)
        r_mat = rho @ yy @ rho.conj() @ yy
        vals = np.linalg.eigvals(r_mat)
        roots = np.sort(np.sqrt(np.maximum(np.real(vals), 0.0)))[::-1]
        return float(max(0.0, roots[0] - roots[1] - roots[2]
                         - roots[3]))

    def entanglement(it, a):
        if len(a) not in (1, 2):
            raise EvalError("entanglement یک یا دو ورودی می‌خواهد: "
                            "[E, info] = entanglement(psi, [dA dB])")
        try:
            arr = np.asarray(H["as_array"](a[0]), dtype=complex)
        except (EvalError, TypeError, ValueError):
            raise EvalError("entanglement: ورودی بردار حالت یا "
                            "ماتریس چگالی عددی است") from None
        if not np.all(np.isfinite(arr)):
            raise EvalError("entanglement: درایه‌ها باید متناهی "
                            "باشند")
        is_vector = arr.ndim == 2 and min(arr.shape) == 1
        schmidt = np.zeros((1, 0))
        rank = 0.0
        if is_vector:
            psi = arr.reshape(-1)
            dim = psi.size
            if dim < 4:
                raise EvalError("entanglement: بردار حالت دست‌کم "
                                "۴ عضو می‌خواهد (دو زیرسامانه)")
            if len(a) == 2:
                try:
                    dims = np.asarray(H["as_array"](a[1]),
                                      dtype=float).ravel()
                except (EvalError, TypeError, ValueError):
                    raise EvalError("entanglement: بُعد زیرسامانه‌ها "
                                    "[dA dB] است") from None
                if dims.size != 2 or np.any(dims != np.round(dims)) \
                        or np.any(dims < 2):
                    raise EvalError("entanglement: بُعد هر زیرسامانه "
                                    "عدد صحیح دست‌کم ۲ است")
                da, db = int(dims[0]), int(dims[1])
                if da * db != dim:
                    raise EvalError("entanglement: حاصل‌ضرب بُعد "
                                    "زیرسامانه‌ها باید طول بردار "
                                    "باشد")
            else:
                root = int(round(math.sqrt(dim)))
                if root * root != dim:
                    raise EvalError("entanglement: برای طول "
                                    "نامربعی بُعد زیرسامانه‌ها "
                                    "[dA dB] داده شود")
                da = db = root
            if abs(float(np.linalg.norm(psi)) - 1.0) > 1e-8:
                raise EvalError("entanglement: حالت باید بهنجار "
                                "باشد")
            mat = psi.reshape(da, db)
            coeffs = np.linalg.svd(mat, compute_uv=False)
            schmidt = coeffs.reshape(1, -1)
            rank = float(np.sum(coeffs > 1e-12))
            rho_a = mat @ mat.conj().T
            rho_b = mat.conj().T @ mat
            entropy = entropy_bits(rho_a)
            if dim == 4:
                rho = np.outer(psi, psi.conj())
                concurrence = concurrence_rho(rho)
                negativity = float(
                    (np.sum(np.abs(np.linalg.eigvalsh(
                        partial_transpose_b(rho)))) - 1.0) / 2.0)
            else:
                concurrence = float("nan")
                negativity = float("nan")
            purity = float(np.real(np.trace(rho_a @ rho_a)))
            kind = "pure"
        elif arr.ndim == 2 and arr.shape == (4, 4):
            if len(a) == 2:
                raise EvalError("entanglement: ماتریس چگالی "
                                "دوکیوبیتی بُعد زیرسامانه "
                                "نمی‌گیرد")
            rho = arr
            if np.max(np.abs(rho - rho.conj().T)) > 1e-8:
                raise EvalError("entanglement: ماتریس چگالی باید "
                                "هرمیتی باشد")
            if abs(float(np.real(np.trace(rho))) - 1.0) > 1e-8:
                raise EvalError("entanglement: رد ماتریس چگالی "
                                "باید ۱ باشد")
            if float(np.min(np.linalg.eigvalsh(rho))) < -1e-8:
                raise EvalError("entanglement: ماتریس چگالی باید "
                                "نیمه‌معین مثبت باشد")
            da = db = 2
            rho_a = np.zeros((2, 2), dtype=complex)
            rho_b = np.zeros((2, 2), dtype=complex)
            for i in range(2):
                for j in range(2):
                    rho_a[i, j] = rho[2 * i, 2 * j] \
                        + rho[2 * i + 1, 2 * j + 1]
                    rho_b[i, j] = rho[i, j] + rho[i + 2, j + 2]
            entropy = entropy_bits(rho_a)
            concurrence = concurrence_rho(rho)
            negativity = float(
                (np.sum(np.abs(np.linalg.eigvalsh(
                    partial_transpose_b(rho)))) - 1.0) / 2.0)
            # Reduced-state purity, same meaning as the pure case.
            purity = float(np.real(np.trace(rho_a @ rho_a)))
            kind = "mixed"
        else:
            raise EvalError("entanglement: ورودی یا بردار حالت "
                            "است یا ماتریس چگالی ۴ در ۴ دوکیوبیتی")
        entangled = entropy > 1e-10 if kind == "pure" \
            else concurrence > 1e-10
        fields = ["kind", "entropyBits", "schmidtCoeffs",
                  "schmidtRank", "concurrence", "negativity",
                  "purity", "reducedA", "reducedB", "isEntangled",
                  "dimA", "dimB"]
        row = {
            "kind": kind,
            "entropyBits": num(entropy),
            "schmidtCoeffs": np.asarray(schmidt, dtype=float),
            "schmidtRank": num(rank),
            "concurrence": num(concurrence),
            "negativity": num(negativity),
            "purity": num(purity),
            "reducedA": rho_a,
            "reducedB": rho_b,
            "isEntangled": H["logical_scalar"](entangled),
            "dimA": num(da),
            "dimB": num(db),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(entropy), info])

    return {"entanglement": (
        entanglement,
        "[E, info] = entanglement(psi, [dA dB])  یا  "
        "[E, info] = entanglement(rho)\n"
        "سنجش درهم‌تنیدگی دوسامانه‌ای: برای حالت خالص psi ضرایب "
        "اشمیت از SVD، آنتروپی فون‌نویمان کاهش‌یافته به بیت (E)، "
        "رتبهٔ اشمیت و برای دو کیوبیت هم‌روندی (concurrence) و "
        "منفی‌بودن (negativity)؛ بُعد زیرسامانه‌ها [dA dB] است و "
        "پیش‌فرض تقسیم برابر. برای ماتریس چگالی ۴ در ۴ دوکیوبیتی "
        "rho هم‌روندی ووتزر و منفی‌بودن از ترانهادهٔ جزئی حساب "
        "می‌شود و E آنتروپی کاهش‌یافته است. info ماتریس‌های "
        "کاهش‌یافته و خلوص را نیز می‌دهد.\n"
        "مثال: [E, info] = entanglement([1; 0; 0; 1]/sqrt(2))",
        (-1, 2), "کوانتوم و کدگذاری")}
