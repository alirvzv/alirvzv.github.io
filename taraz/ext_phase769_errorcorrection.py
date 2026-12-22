"""Phase 769: errorcorrection -- quantum error-correcting codes.

Three-qubit bit-flip and phase-flip repetition codes and Shor's
nine-qubit code.  The logical state is encoded, a chosen
single-qubit Pauli error is applied, the stabiliser syndrome is
measured (projection onto the syndrome eigenspace), the correction
is looked up in a table generated from the stabilisers themselves
-- every single-qubit Pauli's syndrome is computed, never
hard-coded -- and the state is decoded by projection onto the
logical basis.  Errors outside a code's correctable set (e.g. a
phase error in the bit-flip code) are corrected as far as the
syndrome allows and reported with their true fidelity.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    paulis = {
        "I": np.eye(2, dtype=complex),
        "X": np.array([[0, 1], [1, 0]], complex),
        "Y": np.array([[0, -1j], [1j, 0]], complex),
        "Z": np.diag([1.0, -1.0]).astype(complex),
    }

    def kron_all(mats):
        out = np.array([[1.0]], dtype=complex)
        for m in mats:
            out = np.kron(out, m)
        return out

    def pauli_string(spec):
        # spec like "ZZI": one Pauli letter per qubit, qubit 1 first.
        return kron_all([paulis[ch] for ch in spec])

    def basis_state(bits):
        vec = np.zeros(1 << len(bits), dtype=complex)
        idx = 0
        for b in bits:
            idx = 2 * idx + b
        vec[idx] = 1.0
        return vec

    def code_definition(name):
        if name in ("bitflip", "bit-flip", "repetition"):
            zero = basis_state([0, 0, 0])
            one = basis_state([1, 1, 1])
            stabilisers = ["ZZI", "IZZ"]
            correctable = ("X",)
            return "bitflip", 3, zero, one, stabilisers, correctable
        if name in ("phaseflip", "phase-flip"):
            plus = np.array([1, 1], complex) / math.sqrt(2)
            minus = np.array([1, -1], complex) / math.sqrt(2)
            zero = kron_all([plus.reshape(2, 1)] * 3).reshape(-1)
            one = kron_all([minus.reshape(2, 1)] * 3).reshape(-1)
            stabilisers = ["XXI", "IXX"]
            correctable = ("Z",)
            return "phaseflip", 3, zero, one, stabilisers, \
                correctable
        if name in ("shor", "shor9", "ninequbit"):
            block0 = (basis_state([0, 0, 0])
                      + basis_state([1, 1, 1])) / math.sqrt(2)
            block1 = (basis_state([0, 0, 0])
                      - basis_state([1, 1, 1])) / math.sqrt(2)
            zero = kron_all([block0.reshape(8, 1)] * 3).reshape(-1)
            one = kron_all([block1.reshape(8, 1)] * 3).reshape(-1)
            stabilisers = ["ZZIIIIIII", "IZZIIIIII",
                           "IIIZZIIII", "IIIIZZIII",
                           "IIIIIIZZI", "IIIIIIIZZ",
                           "XXXXXXIII", "IIIXXXXXX"]
            correctable = ("X", "Y", "Z")
            return "shor", 9, zero, one, stabilisers, correctable
        raise EvalError("errorcorrection: کد ناشناخته؛ کدها "
                        "'bitflip' و 'phaseflip' و 'shor' هستند")

    def syndrome_of(state, stab_mats):
        bits = []
        for mat in stab_mats:
            expect = float(np.real(np.vdot(state, mat @ state)))
            bits.append(0 if expect > 0 else 1)
        return bits

    def errorcorrection(it, a):
        if not 1 <= len(a) <= 4:
            raise EvalError("errorcorrection یک تا چهار ورودی "
                            "می‌خواهد: [psiOut, info] = "
                            "errorcorrection(psi, 'shor', 5, 'Y')")
        try:
            arr = np.asarray(H["as_array"](a[0]), dtype=complex)
        except (EvalError, TypeError, ValueError):
            raise EvalError("errorcorrection: حالت منطقی بردار "
                            "دو عضوی است") from None
        if arr.size != 2 or min(arr.shape) != 1:
            raise EvalError("errorcorrection: حالت منطقی بردار "
                            "دو عضوی [alpha; beta] است")
        psi = arr.reshape(2)
        if not np.all(np.isfinite(psi)) \
                or abs(float(np.linalg.norm(psi)) - 1.0) > 1e-8:
            raise EvalError("errorcorrection: حالت منطقی باید "
                            "بهنجار و متناهی باشد")
        code_name = "shor"
        if len(a) >= 2:
            t = H["text_of"](a[1])
            if t is None:
                raise EvalError("errorcorrection: نام کد رشته است")
            code_name = t.strip().lower()
        canon, nq, zero, one, stabilisers, correctable = \
            code_definition(code_name)
        qubit = 1
        if len(a) >= 3:
            try:
                qubit = float(H["scalar"](a[2]))
            except (EvalError, TypeError, ValueError):
                raise EvalError("errorcorrection: شمارهٔ کیوبیت "
                                "خطا عدد صحیح است") from None
            if qubit != int(qubit) or not 1 <= qubit <= nq:
                raise EvalError(
                    f"errorcorrection: شمارهٔ کیوبیت خطا میان ۱ "
                    f"و {nq} است")
            qubit = int(qubit)
        err_name = "I"
        if len(a) >= 4:
            t = H["text_of"](a[3])
            if t is None or t.strip().upper() not in paulis:
                raise EvalError("errorcorrection: خطا یکی از "
                                "'I' و 'X' و 'Y' و 'Z' است")
            err_name = t.strip().upper()

        encoded = psi[0] * zero + psi[1] * one
        stab_mats = [pauli_string(s) for s in stabilisers]

        def apply_pauli(state, q, letter):
            spec = ["I"] * nq
            spec[q - 1] = letter
            return pauli_string("".join(spec)) @ state

        corrupted = apply_pauli(encoded, qubit, err_name)
        syndrome = syndrome_of(corrupted, stab_mats)
        # Syndrome table generated from the stabilisers: the
        # syndrome of every correctable single-qubit Pauli applied
        # to a code state.  Only the code's correctable letters
        # are candidates -- in the phase-flip code Y shares Z's
        # syndrome but differs by a logical X, so a table over
        # all Paulis would miscorrect.
        # Zero syndrome means no correction: an undetectable
        # logical error (e.g. Z in the bit-flip code) also has
        # zero syndrome and must not be "corrected" by guessing.
        correction = None
        for q in range(1, nq + 1) if any(syndrome) else ():
            for letter in correctable:
                trial = apply_pauli(encoded, q, letter)
                if syndrome_of(trial, stab_mats) == syndrome:
                    correction = (q, letter)
                    break
            if correction is not None:
                break
        if correction is None:
            corrected = corrupted
            corr_qubit, corr_letter = 0, "I"
        else:
            corr_qubit, corr_letter = correction
            corrected = apply_pauli(corrupted, corr_qubit,
                                    corr_letter)
        # Decode by projection onto the logical basis; renormalise
        # so an uncorrectable error reports its true overlap.
        decoded = np.array([np.vdot(zero, corrected),
                            np.vdot(one, corrected)])
        weight = float(np.sum(np.abs(decoded) ** 2))
        if weight > 1e-15:
            decoded = decoded / math.sqrt(weight)
        fidelity = float(abs(np.vdot(psi, decoded)) ** 2) \
            if weight > 1e-15 else 0.0
        fields = ["code", "nQubits", "syndrome", "errorQubit",
                  "errorType", "correctionQubit", "correctionType",
                  "correctable", "fidelity", "encodedState",
                  "correctedState"]
        row = {
            "code": canon,
            "nQubits": num(nq),
            "syndrome": np.array([syndrome], dtype=float),
            "errorQubit": num(qubit),
            "errorType": err_name,
            "correctionQubit": num(corr_qubit),
            "correctionType": corr_letter,
            "correctable": H["logical_scalar"](
                err_name == "I" or err_name in correctable),
            "fidelity": num(min(1.0, fidelity)),
            "encodedState": encoded.reshape(-1, 1),
            "correctedState": corrected.reshape(-1, 1),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [decoded.reshape(2, 1), info])

    return {"errorcorrection": (
        errorcorrection,
        "[psiOut, info] = errorcorrection(psi, code, qubit, pauli)\n"
        "تصحیح خطای کوانتومی با کدهای 'bitflip' و 'phaseflip' "
        "سه‌کیوبیتی و کد 'shor' نه‌کیوبیتی: حالت منطقی بهنجار psi "
        "رمزگذاری می‌شود، خطای پائولی pauli ('X' یا 'Y' یا 'Z') "
        "روی کیوبیت qubit (یک‌مبنا) اعمال، سندرم پایدارسازها "
        "اندازه‌گیری و اصلاح از جدول سندرمِ ساخته‌شده از خود "
        "پایدارسازها برداشته می‌شود، سپس رمزگشایی با تصویر روی "
        "پایهٔ منطقی. پیش‌فرض‌ها کد shor و بی‌خطایی است. info "
        "سندرم، اصلاح اعمال‌شده، تصحیح‌پذیر بودن خطا در این کد و "
        "وفاداری خروجی به ورودی را می‌دهد؛ خطای بیرون از مجموعهٔ "
        "تصحیح‌پذیر با وفاداری راستینش گزارش می‌شود.\n"
        "مثال: [psiOut, info] = errorcorrection([0.6; 0.8], "
        "'shor', 5, 'Y')",
        (-1, 2), "کوانتوم و کدگذاری")}
