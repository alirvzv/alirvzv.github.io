"""Phase 653: Shamir secret sharing (shamir) over GF(2^8).

Byte-wise Shamir sharing in GF(256) with the AES polynomial
x^8+x^4+x^3+x+1 (0x11b): for each secret byte an independent random
polynomial of degree k-1 with that byte as constant term is evaluated
at x = 1..n.  Any k shares reconstruct by Lagrange interpolation at
x = 0; k-1 shares give no information about the secret (each byte
remains uniform).  A share is hex: one x byte followed by the y
bytes.  An optional seed makes splitting reproducible for tests
only -- seeded shares are predictable.  Secrets are text (UTF-8).
"""

_EXP = [0] * 512
_LOG = [0] * 256
_x = 1
for _i in range(255):
    _EXP[_i] = _x
    _LOG[_x] = _i
    # Generator 3 (2 is not primitive modulo 0x11b; its order is 51).
    _x2 = _x << 1
    if _x2 & 0x100:
        _x2 ^= 0x11B
    _x = (_x2 ^ _x) & 0xFF
for _i in range(255, 512):
    _EXP[_i] = _EXP[_i - 255]


def _mul(a, b):
    if a == 0 or b == 0:
        return 0
    return _EXP[_LOG[a] + _LOG[b]]


def _div(a, b):
    if a == 0:
        return 0
    return _EXP[(_LOG[a] - _LOG[b]) % 255]


def _eval_poly(coeffs, x):
    # coeffs[0] is the constant term (the secret byte).
    result = 0
    for c in reversed(coeffs):
        result = _mul(result, x) ^ c
    return result


def _interpolate_at_zero(points):
    # points: list of (x, y); returns f(0).
    result = 0
    for i, (xi, yi) in enumerate(points):
        num, den = 1, 1
        for j, (xj, _) in enumerate(points):
            if i == j:
                continue
            num = _mul(num, xj)
            den = _mul(den, xi ^ xj)
        result ^= _mul(yi, _div(num, den))
    return result


def register(H):
    EvalError = H["EvalError"]
    CellArray = H["CellArray"]

    def text(v, what):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"shamir: {what} باید رشته باشد")
        return t

    def count(v, what, lo, hi):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"shamir: {what} باید عدد صحیح باشد") \
                from None
        if x != int(x) or not lo <= x <= hi:
            raise EvalError(f"shamir: {what} عدد صحیح میان {lo} و "
                            f"{hi} است")
        return int(x)

    def shamir(it, a):
        if not a:
            raise EvalError("shamir عمل می‌خواهد: shares = shamir("
                            "'split', 'secret', 3, 5)")
        action = text(a[0], "عمل").strip().lower()
        if action == "split":
            if len(a) not in (4, 5):
                raise EvalError("shamir: split راز، آستانه k و شمار "
                                "سهم n می‌خواهد: shares = shamir("
                                "'split', secret, k, n)")
            secret = text(a[1], "راز").encode("utf-8")
            if not secret:
                raise EvalError("shamir: راز تهی نیست")
            if len(secret) > 4096:
                raise EvalError("shamir: راز حداکثر 4096 بایت است")
            k = count(a[2], "آستانه k", 2, 255)
            n = count(a[3], "شمار سهم n", 2, 255)
            if k > n:
                raise EvalError("shamir: آستانه k از شمار سهم n "
                                "بزرگ‌تر نیست")
            if len(a) == 5:
                import random
                rng = random.Random(count(a[4], "بذر", -2 ** 53,
                                          2 ** 53))
                rand_byte = lambda: rng.randrange(256)
            else:
                import secrets
                rand_byte = lambda: secrets.randbelow(256)
            shares = [bytearray([x]) for x in range(1, n + 1)]
            for byte in secret:
                coeffs = [byte] + [rand_byte() for _ in range(k - 1)]
                for x in range(1, n + 1):
                    shares[x - 1].append(_eval_poly(coeffs, x))
            return CellArray([[s.hex() for s in shares]])
        if action == "combine":
            if len(a) != 2:
                raise EvalError("shamir: combine آرایهٔ سلولی سهم‌ها "
                                "را می‌خواهد: secret = shamir("
                                "'combine', shares(1:3))")
            v = a[1]
            if not isinstance(v, CellArray) or not v.data:
                raise EvalError("shamir: سهم‌ها آرایهٔ سلولی رشته‌های "
                                "هگزادسیمال‌اند")
            items = [v.data[i][j] for i in range(len(v.data))
                     for j in range(len(v.data[0]))]
            if len(items) < 2:
                raise EvalError("shamir: دست‌کم دو سهم لازم است")
            parsed = []
            for item in items:
                t = H["text_of"](item)
                if t is None:
                    raise EvalError("shamir: هر سهم رشتهٔ "
                                    "هگزادسیمال است")
                s = t.strip().lower()
                if len(s) % 2 or len(s) < 4 or any(
                        c not in "0123456789abcdef" for c in s):
                    raise EvalError("shamir: هر سهم هگزادسیمال با "
                                    "طول زوج و دست‌کم 2 بایت است")
                raw = bytes.fromhex(s)
                parsed.append((raw[0], raw[1:]))
            xs = [x for x, _ in parsed]
            if 0 in xs or len(set(xs)) != len(xs):
                raise EvalError("shamir: مختصات x سهم‌ها ناصفر و "
                                "یکتا هستند")
            lengths = {len(y) for _, y in parsed}
            if len(lengths) != 1:
                raise EvalError("shamir: همهٔ سهم‌ها هم‌طول‌اند")
            size = lengths.pop()
            secret = bytes(
                _interpolate_at_zero([(x, y[pos])
                                      for x, y in parsed])
                for pos in range(size))
            try:
                return secret.decode("utf-8")
            except UnicodeDecodeError:
                raise EvalError("shamir: راز بازسازی‌شده UTF-8 معتبر "
                                "نیست؛ سهم‌ها ناکافی یا خطا هستند") \
                    from None
        raise EvalError("shamir: عمل یکی از 'split' و 'combine' است")

    return {"shamir": (
        shamir,
        "shares = shamir('split', secret, k, n) / secret = shamir("
        "'combine', shares(1:k))\n"
        "اشتراک راز شمیر بایت‌به‌بایت روی GF(256): هر k سهم از n سهم "
        "راز را بازمی‌سازد و k-1 سهم هیچ اطلاعی از راز نمی‌دهد. سهم "
        "رشتهٔ هگزادسیمال است (یک بایت x و سپس بایت‌های y). بذر "
        "اختیاری پنجم فقط برای آزمون تکرارپذیر است.\n"
        "مثال: shares = shamir('split', 'salam-secret', 3, 5); "
        "secret = shamir('combine', {shares{2}, shares{4}, "
        "shares{5}});",
        (-1, 1), "رمزنگاری و امنیت داده")}
