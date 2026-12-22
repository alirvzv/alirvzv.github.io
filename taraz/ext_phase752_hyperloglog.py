"""Phase 752: HyperLogLog cardinality estimation (hyperloglog).

Flajolet et al.: the first p bits of a 64-bit hash choose one of
m = 2^p registers; each register keeps the maximum rank (position
of the first 1-bit) seen in the remaining bits.  The raw estimate
alpha_m * m^2 / sum(2^-M[j]) gets the small-range linear-counting
correction and the large-range 64-bit correction.  Standard error
is about 1.04/sqrt(m).  Items are strings or numbers, hashed with
SHA-256 (first 8 bytes), so duplicates never move a register.
"""
import hashlib
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def items_of(v):
        if isinstance(v, CellArray):
            items = [v.data[i][j] for i in range(len(v.data))
                     for j in range(len(v.data[0]))] if v.data else []
            out = []
            for it in items:
                t = H["text_of"](it)
                if t is None:
                    raise EvalError("hyperloglog: هر عنصر باید رشته "
                                    "باشد")
                out.append(t)
            return out
        t = H["text_of"](v)
        if t is not None:
            return [t]
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError("hyperloglog: عناصر آرایهٔ سلولی "
                            "رشته‌ها یا بردار عددی‌اند") from None
        return [repr(float(x)) for x in arr.ravel(order="F")]

    def hyperloglog(it, a):
        if len(a) not in (1, 2):
            raise EvalError("hyperloglog عناصر و دقت p می‌خواهد: "
                            "out = hyperloglog({'a', 'b', 'a'}, 10)")
        items = items_of(a[0])
        if not items:
            raise EvalError("hyperloglog: دست‌کم یک عنصر لازم است")
        if len(items) > 200000:
            raise EvalError("hyperloglog: بیش از 200000 عنصر پذیرفته "
                            "نمی‌شود")
        p = 10
        if len(a) == 2:
            try:
                pv = float(H["scalar"](a[1]))
            except EvalError:
                raise EvalError("hyperloglog: دقت p عدد صحیح است") \
                    from None
            if pv != int(pv) or not 4 <= pv <= 18:
                raise EvalError("hyperloglog: دقت p میان 4 و 18 است")
            p = int(pv)
        m = 1 << p
        registers = [0] * m
        rest_bits = 64 - p
        for item in items:
            h = int.from_bytes(
                hashlib.sha256(item.encode("utf-8")).digest()[:8],
                "big")
            idx = h >> rest_bits
            w = h & ((1 << rest_bits) - 1)
            # Rank: position of first 1-bit in the rest, capped.
            rank = rest_bits - w.bit_length() + 1 if w else \
                rest_bits + 1
            if rank > registers[idx]:
                registers[idx] = rank

        if m == 16:
            alpha = 0.673
        elif m == 32:
            alpha = 0.697
        elif m == 64:
            alpha = 0.709
        else:
            alpha = 0.7213 / (1 + 1.079 / m)
        harmonic = sum(2.0 ** (-r) for r in registers)
        estimate = alpha * m * m / harmonic
        zeros = registers.count(0)
        correction = "none"
        if estimate <= 2.5 * m and zeros > 0:
            estimate = m * math.log(m / zeros)
            correction = "linear-counting"
        elif estimate > (1 << 64) / 30:
            estimate = -(1 << 64) * math.log(
                1 - estimate / (1 << 64))
            correction = "large-range"

        fields = ["estimate", "registers", "m", "p", "itemCount",
                  "zeroRegisters", "stdError", "correction",
                  "maxRegister"]
        row = {
            "estimate": num(estimate),
            "registers": np.array([list(map(float, registers))]),
            "m": num(m),
            "p": num(p),
            "itemCount": num(len(items)),
            "zeroRegisters": num(zeros),
            "stdError": num(1.04 / math.sqrt(m)),
            "correction": correction,
            "maxRegister": num(max(registers)),
        }
        return StructArray(fields, [[row]])

    return {"hyperloglog": (
        hyperloglog,
        "out = hyperloglog(items, p)\n"
        "برآورد شمار عناصر متمایز با HyperLogLog: p بیت نخست هش "
        "64‌بیتی یکی از m = 2^p ثبات را برمی‌گزیند و هر ثبات "
        "بیشینهٔ رتبه (جای نخستین بیت یک در بیت‌های مانده) را نگه "
        "می‌دارد؛ برآورد خام با تصحیح شمارش خطی در دامنهٔ کوچک و "
        "تصحیح دامنهٔ بزرگ همراه است و خطای استاندارد آن حدود "
        "1.04/sqrt(m) است. تکراری‌ها هیچ ثباتی را جابه‌جا نمی‌کنند "
        "و حافظه فقط m بایت است، هرچند جریان هر اندازه بزرگ باشد.\n"
        "مثال: out = hyperloglog({'a', 'b', 'c', 'a', 'd', 'b'}, "
        "10);",
        (-1, 1), "دادهٔ بزرگ و سامانه")}
