"""Phase 952: homomorphic encryption (elgamal), multiplicative.

The existing homomorphic builtin is Paillier (additive).  This
is the multiplicative counterpart: ElGamal in the order-q
subgroup of Z_p^* (p = 2q+1), c = (g^r, m * y^r) mod p.
Multiplying two ciphertexts componentwise encrypts the product
of the plaintexts, raising a ciphertext to a scalar k encrypts
m^k, and multiplying by an encryption of 1 re-randomises --
all without the private key, the operations a tally or ballot
aggregator needs.  'keygen' takes (bits, seed) for a generated
safe-prime group or explicit (p, g, x) for hand checking;
values travel as hex strings, plaintexts numeric or hex.
"""
import random
import secrets


def _is_probable_prime(n, rng, rounds=24):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for _ in range(rounds):
        a = rng.randrange(2, n - 1)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _safe_prime(bits, rng):
    while True:
        q = rng.getrandbits(bits - 1) | (1 << (bits - 2)) | 1
        if not _is_probable_prime(q, rng):
            continue
        p = 2 * q + 1
        if p.bit_length() == bits and _is_probable_prime(p, rng):
            for h in range(2, 100):
                g = h * h % p
                if g != 1:
                    return p, q, g


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def text(v, what):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"elgamal: {what} باید رشته باشد")
        return t

    def bigint(v, what):
        t = H["text_of"](v)
        if t is not None:
            t = t.strip().lower()
            if t.startswith("0x"):
                t = t[2:]
            if not t or any(c not in "0123456789abcdef"
                            for c in t):
                raise EvalError(
                    f"elgamal: {what} عدد یا رشتهٔ هگزادسیمال "
                    "است")
            return int(t, 16)
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(
                f"elgamal: {what} عدد یا رشتهٔ هگزادسیمال است") \
                from None
        if x != int(x) or abs(x) >= 2 ** 53:
            raise EvalError(f"elgamal: {what} عدد صحیح دقیق است")
        return int(x)

    def cipher(c1, c2):
        fields = ["c1", "c2"]
        row = {"c1": format(c1, "x"), "c2": format(c2, "x")}
        return StructArray(fields, [[row]])

    def keygen(a):
        # keygen(bits, seed?) or keygen(p, g, x) with p > 4096
        # or three arguments; two numeric args <= 4096 = bits.
        if len(a) == 4:
            p = bigint(a[1], "p")
            g = bigint(a[2], "g")
            x = bigint(a[3], "x")
            if p <= 3 or not 1 < g < p or x < 1:
                raise EvalError(
                    "elgamal: p و g و x معتبر نیستند")
            q = (p - 1) // 2
        elif 2 <= len(a) <= 3:
            bits = bigint(a[1], "bits")
            if not 16 <= bits <= 2048:
                raise EvalError(
                    "elgamal: bits میان 16 و 2048 است")
            if len(a) == 3:
                rng = random.Random(bigint(a[2], "seed"))
            else:
                rng = random.Random(secrets.randbits(256))
            p, q, g = _safe_prime(bits, rng)
            x = rng.randrange(2, q)
        else:
            raise EvalError(
                "elgamal: keygen یا (bits, seed) یا (p, g, x) "
                "می‌خواهد")
        y = pow(g, x, p)
        fields = ["p", "q", "g", "x", "y"]
        row = {"p": format(p, "x"), "q": format(q, "x"),
               "g": format(g, "x"), "x": format(x, "x"),
               "y": format(y, "x")}
        return StructArray(fields, [[row]])

    def encrypt(a):
        if not 5 <= len(a) <= 6:
            raise EvalError(
                "elgamal: encrypt پیام و p و g و y و r اختیاری "
                "می‌خواهد")
        m = bigint(a[1], "m")
        p = bigint(a[2], "p")
        g = bigint(a[3], "g")
        y = bigint(a[4], "y")
        if p <= 3 or not 0 < m < p or not 1 < g < p or \
                not 1 <= y < p:
            raise EvalError(
                "elgamal: پیام در (0, p) و کلید معتبر لازم است")
        if len(a) == 6:
            r = bigint(a[5], "r")
            if r < 1:
                raise EvalError("elgamal: r مثبت است")
        else:
            r = secrets.randbelow((p - 1) // 2 - 1) + 1
        return cipher(pow(g, r, p), m * pow(y, r, p) % p)

    def decrypt(a):
        if len(a) != 5:
            raise EvalError(
                "elgamal: decrypt دو جزء رمز و p و x می‌خواهد")
        c1 = bigint(a[1], "c1")
        c2 = bigint(a[2], "c2")
        p = bigint(a[3], "p")
        x = bigint(a[4], "x")
        if p <= 3 or not 0 < c1 < p or not 0 <= c2 < p or x < 1:
            raise EvalError("elgamal: ورودی decrypt معتبر نیست")
        m = c2 * pow(pow(c1, x, p), -1, p) % p
        fields = ["m", "mHex"]
        row = {"m": num(m) if m < 2 ** 53 else num(float("nan")),
               "mHex": format(m, "x")}
        return StructArray(fields, [[row]])

    def multiply(a):
        if len(a) != 6:
            raise EvalError(
                "elgamal: multiply دو رمز و p می‌خواهد")
        c1a, c2a, c1b, c2b, p = (bigint(a[i], "c")
                                  for i in range(1, 6))
        if p <= 3:
            raise EvalError("elgamal: p معتبر نیست")
        return cipher(c1a * c1b % p, c2a * c2b % p)

    def power(a):
        if len(a) != 5:
            raise EvalError(
                "elgamal: power رمز و p و توان k می‌خواهد")
        c1 = bigint(a[1], "c1")
        c2 = bigint(a[2], "c2")
        p = bigint(a[3], "p")
        k = bigint(a[4], "k")
        if p <= 3 or k < 0:
            raise EvalError("elgamal: p و k معتبر نیستند")
        return cipher(pow(c1, k, p), pow(c2, k, p))

    def rerandomize(a):
        if not 6 <= len(a) <= 7:
            raise EvalError(
                "elgamal: rerandomize رمز و p و g و y و r "
                "اختیاری می‌خواهد")
        c1 = bigint(a[1], "c1")
        c2 = bigint(a[2], "c2")
        p = bigint(a[3], "p")
        g = bigint(a[4], "g")
        y = bigint(a[5], "y")
        if p <= 3:
            raise EvalError("elgamal: p معتبر نیست")
        if len(a) == 7:
            r = bigint(a[6], "r")
            if r < 1:
                raise EvalError("elgamal: r مثبت است")
        else:
            r = secrets.randbelow((p - 1) // 2 - 1) + 1
        return cipher(c1 * pow(g, r, p) % p,
                      c2 * pow(y, r, p) % p)

    def elgamal(it, a):
        if not a:
            raise EvalError(
                "elgamal عمل می‌خواهد: key = elgamal('keygen', "
                "256)")
        action = text(a[0], "عمل").strip().lower()
        handlers = {"keygen": keygen, "encrypt": encrypt,
                    "decrypt": decrypt, "multiply": multiply,
                    "power": power, "rerandomize": rerandomize}
        if action not in handlers:
            raise EvalError(
                "elgamal: عمل یکی از 'keygen' و 'encrypt' و "
                "'decrypt' و 'multiply' و 'power' و "
                "'rerandomize' است")
        return handlers[action](a)

    return {"elgamal": (
        elgamal,
        "key = elgamal('keygen', bits, seed) / c = "
        "elgamal('encrypt', m, key.p, key.g, key.y) / out = "
        "elgamal('decrypt', c.c1, c.c2, key.p, key.x) / c = "
        "elgamal('multiply', c1.c1, c1.c2, c2.c1, c2.c2, key.p) "
        "/ c = elgamal('power', c.c1, c.c2, key.p, k)\n"
        "رمز هم‌ریخت ضربی ال‌گمال در زیرگروه مرتبهٔ q از Z_p: "
        "ضرب دو رمز متن آشکارها را ضرب می‌کند، توان k آن را به "
        "توان k می‌رساند و rerandomize بدون تغییر متن رمز تازه "
        "می‌سازد، همه بی کلید خصوصی؛ مکمل homomorphic پاییر که "
        "جمعی است. بذر و r صریح فقط برای تست‌اند.\n"
        "مثال: key = elgamal('keygen', 23, 5, 6); "
        "c = elgamal('encrypt', 7, key.p, key.g, key.y, 3); "
        "out = elgamal('decrypt', c.c1, c.c2, key.p, key.x);",
        (-1, 1), "رمزنگاری و امنیت داده")}
