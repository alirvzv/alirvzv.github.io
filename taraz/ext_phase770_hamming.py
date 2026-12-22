"""Phase 770: hammingcode and reedsolomon -- classical ECC.

hammingcode: general Hamming (2^r-1, 2^r-1-r) code, parity bits
at power-of-two positions (1-based), even parity, single-error
correction on decode via the syndrome (which is the 1-based error
position).  Named hammingcode because plain `hamming` is already
the Hamming window builtin.

reedsolomon: systematic Reed-Solomon over GF(2^m), m = 4 or 8,
generator roots alpha^1..alpha^nsym; decoding by syndromes,
Berlekamp-Massey, Chien search and Forney magnitudes, correcting
up to floor(nsym/2) symbol errors and rejecting uncorrectable
words instead of returning silent garbage.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def int_vector(value, name, lo, hi):
        try:
            arr = np.asarray(H["as_array"](value), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(f"{name}: ورودی بردار عددی است") \
                from None
        if arr.size == 0 or min(arr.shape) != 1:
            raise EvalError(f"{name}: ورودی بردار ناتهی است")
        out = []
        for v in arr.ravel():
            if not math.isfinite(v) or v != int(v) \
                    or not lo <= v <= hi:
                raise EvalError(
                    f"{name}: هر عضو عدد صحیح میان {lo} و {hi} "
                    "است")
            out.append(int(v))
        return out

    # ------------------------------------------------ hammingcode
    def hammingcode(it, a):
        if not 1 <= len(a) <= 3:
            raise EvalError("hammingcode یک تا سه ورودی می‌خواهد: "
                            "[code, info] = hammingcode(data, r) "
                            "یا [data, info] = "
                            "hammingcode(code, 'decode', r)")
        decode = False
        r = 3
        for v in a[1:]:
            t = H["text_of"](v)
            if t is not None:
                if t.strip().lower() != "decode":
                    raise EvalError("hammingcode: تنها گزینهٔ "
                                    "متنی 'decode' است")
                decode = True
            else:
                try:
                    r = float(H["scalar"](v))
                except (EvalError, TypeError, ValueError):
                    raise EvalError("hammingcode: r عدد صحیح است") \
                        from None
                if r != int(r) or not 2 <= r <= 6:
                    raise EvalError("hammingcode: r عدد صحیح میان "
                                    "۲ و ۶ است")
                r = int(r)
        n = (1 << r) - 1
        k = n - r
        parity_pos = [1 << i for i in range(r)]
        data_pos = [p for p in range(1, n + 1)
                    if p not in parity_pos]
        if not decode:
            data = int_vector(a[0], "hammingcode", 0, 1)
            if len(data) != k:
                raise EvalError(
                    f"hammingcode: با r={r} داده دقیقاً {k} بیت "
                    f"است (کد ({n},{k}))")
            code = [0] * n
            for pos, bit in zip(data_pos, data):
                code[pos - 1] = bit
            for i, pos in enumerate(parity_pos):
                parity = 0
                for p in range(1, n + 1):
                    if p & pos and p != pos:
                        parity ^= code[p - 1]
                code[pos - 1] = parity
            syndrome = [0] * r
            error_pos = 0
            corrected = code
            result = code
        else:
            code = int_vector(a[0], "hammingcode", 0, 1)
            if len(code) != n:
                raise EvalError(
                    f"hammingcode: با r={r} واژهٔ کد دقیقاً {n} "
                    "بیت است")
            syndrome = []
            error_pos = 0
            for i, pos in enumerate(parity_pos):
                parity = 0
                for p in range(1, n + 1):
                    if p & pos:
                        parity ^= code[p - 1]
                syndrome.append(parity)
                if parity:
                    error_pos += pos
            corrected = list(code)
            if error_pos:
                corrected[error_pos - 1] ^= 1
            result = [corrected[p - 1] for p in data_pos]
        fields = ["n", "k", "r", "minDistance", "parityPositions",
                  "syndrome", "errorPosition", "correctedCode",
                  "mode"]
        row = {
            "n": num(n),
            "k": num(k),
            "r": num(r),
            "minDistance": num(3),
            "parityPositions": np.array([parity_pos], dtype=float),
            "syndrome": np.array([syndrome], dtype=float),
            "errorPosition": num(error_pos),
            "correctedCode": np.array([corrected], dtype=float),
            "mode": "decode" if decode else "encode",
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [np.array([result], dtype=float),
                              info])

    # ------------------------------------------------ reedsolomon
    class Galois:
        def __init__(self, m, poly):
            self.m = m
            self.order = (1 << m) - 1
            self.exp = [0] * (2 * self.order)
            self.log = [0] * (1 << m)
            x = 1
            for i in range(self.order):
                self.exp[i] = x
                self.log[x] = i
                x <<= 1
                if x & (1 << m):
                    x ^= poly
            for i in range(self.order, 2 * self.order):
                self.exp[i] = self.exp[i - self.order]

        def mul(self, a, b):
            if a == 0 or b == 0:
                return 0
            return self.exp[self.log[a] + self.log[b]]

        def div(self, a, b):
            if a == 0:
                return 0
            return self.exp[(self.log[a] - self.log[b])
                            % self.order]

    def poly_mul(gf, p, q):
        out = [0] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            for j, b in enumerate(q):
                out[i + j] ^= gf.mul(a, b)
        return out

    def poly_eval(gf, p, x):
        y = 0
        for c in p:
            y = gf.mul(y, x) ^ c
        return y

    def rs_encode(gf, msg, nsym):
        gen = [1]
        for i in range(1, nsym + 1):
            gen = poly_mul(gf, gen, [1, gf.exp[i]])
        out = list(msg) + [0] * nsym
        for i in range(len(msg)):
            coef = out[i]
            if coef:
                for j in range(len(gen)):
                    out[i + j] ^= gf.mul(gen[j], coef)
        return list(msg) + out[len(msg):], gen

    def rs_decode(gf, code, nsym):
        n = len(code)
        synd = [poly_eval(gf, code, gf.exp[i])
                for i in range(1, nsym + 1)]
        if all(s == 0 for s in synd):
            return list(code), 0, synd
        # Berlekamp-Massey on S_1..S_nsym (lowest degree first).
        conn = [1]
        prev = [1]
        length = 0
        shift = 1
        last_disc = 1
        for idx in range(nsym):
            disc = synd[idx]
            for i in range(1, length + 1):
                disc ^= gf.mul(conn[i], synd[idx - i])
            if disc == 0:
                shift += 1
                continue
            saved = list(conn)
            coef = gf.div(disc, last_disc)
            if len(conn) < len(prev) + shift:
                conn += [0] * (len(prev) + shift - len(conn))
            for i in range(len(prev)):
                conn[i + shift] ^= gf.mul(coef, prev[i])
            if 2 * length <= idx:
                length = idx + 1 - length
                prev = saved
                last_disc = disc
                shift = 1
            else:
                shift += 1
        conn = conn[:length + 1]
        if length == 0 or 2 * length > nsym:
            raise EvalError("reedsolomon: خطاها از توان تصحیح "
                            "کد بیشترند")
        # Chien search: error at exponent e where Lambda(a^-e)=0.
        errors = []
        for i in range(n):
            exponent = n - 1 - i
            xinv = gf.exp[(-exponent) % gf.order]
            y = 0
            for c in reversed(conn):
                y = gf.mul(y, xinv) ^ c
            if y == 0:
                errors.append(i)
        if len(errors) != length:
            raise EvalError("reedsolomon: خطاها از توان تصحیح "
                            "کد بیشترند")
        # Omega(x) = S(x)*Lambda(x) mod x^nsym, S lowest first.
        omega = [0] * nsym
        for i, s in enumerate(synd):
            for j, c in enumerate(conn):
                if i + j < nsym:
                    omega[i + j] ^= gf.mul(s, c)
        deriv = [conn[i] if i % 2 == 1 else 0
                 for i in range(1, len(conn))]
        out = list(code)
        for i in errors:
            exponent = n - 1 - i
            xinv = gf.exp[(-exponent) % gf.order]
            numerator = 0
            for c in reversed(omega):
                numerator = gf.mul(numerator, xinv) ^ c
            denominator = 0
            for c in reversed(deriv):
                denominator = gf.mul(denominator, xinv) ^ c
            if denominator == 0:
                raise EvalError("reedsolomon: خطاها از توان "
                                "تصحیح کد بیشترند")
            out[i] ^= gf.div(numerator, denominator)
        residual = [poly_eval(gf, out, gf.exp[i])
                    for i in range(1, nsym + 1)]
        if any(residual):
            raise EvalError("reedsolomon: خطاها از توان تصحیح "
                            "کد بیشترند")
        return out, len(errors), synd

    def reedsolomon(it, a):
        if not 2 <= len(a) <= 4:
            raise EvalError("reedsolomon دو تا چهار ورودی می‌خواهد: "
                            "[code, info] = reedsolomon(data, "
                            "nsym) یا [data, info] = "
                            "reedsolomon(code, nsym, 'decode', m)")
        try:
            nsym = float(H["scalar"](a[1]))
        except (EvalError, TypeError, ValueError):
            raise EvalError("reedsolomon: nsym شمار نمادهای "
                            "وارسی عدد صحیح است") from None
        if nsym != int(nsym) or nsym < 1:
            raise EvalError("reedsolomon: nsym عدد صحیح مثبت است")
        nsym = int(nsym)
        decode = False
        m = 8
        for v in a[2:]:
            t = H["text_of"](v)
            if t is not None:
                if t.strip().lower() != "decode":
                    raise EvalError("reedsolomon: تنها گزینهٔ "
                                    "متنی 'decode' است")
                decode = True
            else:
                try:
                    m = float(H["scalar"](v))
                except (EvalError, TypeError, ValueError):
                    raise EvalError("reedsolomon: m توان میدان "
                                    "است") from None
                if m not in (4, 8):
                    raise EvalError("reedsolomon: m یا ۴ است "
                                    "(GF(16)) یا ۸ (GF(256))")
                m = int(m)
        gf = Galois(m, 0x13 if m == 4 else 0x11D)
        symbols = int_vector(a[0], "reedsolomon", 0, (1 << m) - 1)
        if len(symbols) + (0 if decode else nsym) > gf.order:
            raise EvalError(
                f"reedsolomon: طول واژه در GF(2^{m}) دست‌کم "
                f"{gf.order} نماد است")
        if decode:
            if len(symbols) <= nsym:
                raise EvalError("reedsolomon: واژهٔ کد باید از "
                                "nsym بلندتر باشد")
            corrected, n_errors, synd = rs_decode(gf, symbols,
                                                  nsym)
            result = corrected[:len(symbols) - nsym]
            gen = None
        else:
            corrected, gen = rs_encode(gf, symbols, nsym)
            result = corrected
            n_errors = 0
            synd = [0] * nsym
        fields = ["n", "k", "nsym", "m", "minDistance",
                  "errorsCorrected", "syndrome", "generator",
                  "correctedCode", "mode"]
        row = {
            "n": num(len(corrected)),
            "k": num(len(corrected) - nsym),
            "nsym": num(nsym),
            "m": num(m),
            "minDistance": num(nsym + 1),
            "errorsCorrected": num(n_errors),
            "syndrome": np.array([synd], dtype=float),
            "generator": (np.array([gen], dtype=float)
                          if gen is not None
                          else np.zeros((1, 0))),
            "correctedCode": np.array([corrected], dtype=float),
            "mode": "decode" if decode else "encode",
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [np.array([result], dtype=float),
                              info])

    return {
        "hammingcode": (
            hammingcode,
            "[code, info] = hammingcode(data, r)  یا  "
            "[data, info] = hammingcode(code, 'decode', r)\n"
            "کد همینگ (۲^r-1, ۲^r-1-r) با بیت‌های وارسی در "
            "جایگاه‌های توان ۲ (یک‌مبنا) و وارسی زوج؛ r پیش‌فرض ۳ "
            "است، یعنی کد (۷,۴). رمزگشایی با سندرم، که خود شمارهٔ "
            "یک‌مبنای بیت خطاست، یک خطای بیت را تصحیح می‌کند. "
            "info جایگاه‌های وارسی، سندرم، جایگاه خطا (صفر یعنی "
            "بی‌خطا) و واژهٔ تصحیح‌شده را می‌دهد. نام تابع "
            "hammingcode است چون hamming پنجرهٔ همینگ است.\n"
            "مثال: [code, info] = hammingcode([1 0 1 1])",
            (-1, 2), "کوانتوم و کدگذاری"),
        "reedsolomon": (
            reedsolomon,
            "[code, info] = reedsolomon(data, nsym, m)  یا  "
            "[data, info] = reedsolomon(code, nsym, 'decode', m)\n"
            "کد رید–سالومون نظام‌مند روی GF(2^m) با m برابر ۸ "
            "(پیش‌فرض، نمادهای بایتی) یا ۴ و nsym نماد وارسی؛ "
            "ریشه‌های مولد alpha^1 تا alpha^nsym هستند. رمزگشایی "
            "با سندرم، برلکمپ–مسی، جست‌وجوی چین و اندازه‌های "
            "فورنی تا floor(nsym/2) خطای نماد را تصحیح می‌کند و "
            "اگر سندرم با هیچ الگوی خطای در توان تصحیح سازگار "
            "نباشد با خطا رد می‌شود. info طول‌ها، "
            "فاصلهٔ کمینه nsym+1، شمار خطاهای تصحیح‌شده، سندرم و "
            "واژهٔ تصحیح‌شده را می‌دهد.\n"
            "مثال: [code, info] = reedsolomon([104 101 108 108 "
            "111], 4)",
            (-1, 2), "کوانتوم و کدگذاری"),
    }
