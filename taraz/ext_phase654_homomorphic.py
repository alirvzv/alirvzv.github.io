"""Phase 654: homomorphic encryption (homomorphic), Paillier.

Paillier additive homomorphism: with n = p*q and g = n+1,
c = g^m * r^n mod n^2 decrypts via lambda = lcm(p-1, q-1) and
mu = (L(g^lambda mod n^2))^-1 mod n, L(u) = (u-1)/n.  Multiplying
ciphertexts adds plaintexts; raising a ciphertext to a scalar
multiplies the plaintext -- all without the private key.  Plaintexts
are integers modulo n; negative inputs wrap modulo n and decryption
returns the representative in [0, n).  Keys and ciphertexts are hex
strings.  A seed makes key generation reproducible for tests only.
"""
import math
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


def _gen_prime(bits, rng):
    while True:
        cand = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        if _is_probable_prime(cand, rng):
            return cand


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def text(v, what):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"homomorphic: {what} باید رشته باشد")
        return t

    def integer(v, what):
        t = H["text_of"](v)
        if t is not None:
            s = t.strip().lower()
            neg = s.startswith("-")
            if neg:
                s = s[1:]
            if s.startswith("0x"):
                s = s[2:]
            if not s or any(c not in "0123456789abcdef" for c in s):
                raise EvalError(f"homomorphic: {what} باید عدد یا "
                                "رشتهٔ هگزادسیمال باشد")
            return -int(s, 16) if neg else int(s, 16)
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"homomorphic: {what} باید عدد یا رشتهٔ "
                            "هگزادسیمال باشد") from None
        if x != int(x) or abs(x) > 2 ** 53:
            raise EvalError(f"homomorphic: {what} عدد صحیح دقیق نیست؛ "
                            "رشتهٔ هگزادسیمال بدهید")
        return int(x)

    def homomorphic(it, a):
        if not a:
            raise EvalError("homomorphic عمل می‌خواهد: key = "
                            "homomorphic('keygen', 1024)")
        action = text(a[0], "عمل").strip().lower()
        if action == "keygen":
            if len(a) not in (1, 2, 3):
                raise EvalError("homomorphic: keygen اندازهٔ بیت و "
                                "بذر اختیاری آزمونی می‌خواهد: key = "
                                "homomorphic('keygen', 1024)")
            bits = integer(a[1], "اندازهٔ کلید") if len(a) >= 2 else 1024
            if bits < 256 or bits > 4096 or bits % 2:
                raise EvalError("homomorphic: اندازهٔ کلید زوج و میان "
                                "256 و 4096 بیت است")
            if len(a) == 3:
                import random
                rng = random.Random(integer(a[2], "بذر"))
            else:
                rng = secrets.SystemRandom()
            while True:
                p = _gen_prime(bits // 2, rng)
                q = _gen_prime(bits // 2, rng)
                if p == q:
                    continue
                n = p * q
                if n.bit_length() != bits:
                    continue
                lam = math.lcm(p - 1, q - 1)
                if math.gcd(lam, n) != 1:
                    continue
                break
            g = n + 1
            # L(g^lam mod n^2) = lam mod n for g = n+1.
            mu = pow(lam % n, -1, n)
            fields = ["n", "g", "lambda", "mu", "bits"]
            row = {"n": format(n, "x"), "g": format(g, "x"),
                   "lambda": format(lam, "x"), "mu": format(mu, "x"),
                   "bits": num(bits)}
            return StructArray(fields, [[row]])
        if action == "encrypt":
            if len(a) not in (3, 4):
                raise EvalError("homomorphic: encrypt پیام عددی و n "
                                "می‌خواهد: c = homomorphic('encrypt', "
                                "42, key.n)")
            m = integer(a[1], "پیام")
            n = integer(a[2], "n")
            if n <= 1:
                raise EvalError("homomorphic: n بزرگ‌تر از 1 است")
            if len(a) == 4:
                import random
                rng = random.Random(integer(a[3], "بذر"))
                r = 1 + rng.randrange(n - 1)
            else:
                r = 1 + secrets.randbelow(n - 1)
            while math.gcd(r, n) != 1:
                r = 1 + secrets.randbelow(n - 1)
            c = pow(n + 1, m % n, n * n) * pow(r, n, n * n) % (n * n)
            return format(c, "x")
        if action == "decrypt":
            if len(a) != 5:
                raise EvalError("homomorphic: decrypt متن رمزشده، n، "
                                "lambda و mu می‌خواهد: m = "
                                "homomorphic('decrypt', c, key.n, "
                                "key.lambda, key.mu)")
            c = integer(a[1], "متن رمزشده")
            n = integer(a[2], "n")
            lam = integer(a[3], "lambda")
            mu = integer(a[4], "mu")
            if n <= 1 or not 0 < c < n * n:
                raise EvalError("homomorphic: متن رمزشده میان 1 و "
                                "n^2-1 است")
            u = pow(c, lam, n * n)
            m = ((u - 1) // n) * mu % n
            return num(m) if m <= 2 ** 53 else format(m, "x")
        if action == "add":
            if len(a) != 4:
                raise EvalError("homomorphic: add دو متن رمزشده و n "
                                "می‌خواهد: c = homomorphic('add', "
                                "c1, c2, key.n)")
            c1 = integer(a[1], "متن رمزشدهٔ نخست")
            c2 = integer(a[2], "متن رمزشدهٔ دوم")
            n = integer(a[3], "n")
            if n <= 1 or not (0 < c1 < n * n and 0 < c2 < n * n):
                raise EvalError("homomorphic: متن‌های رمزشده میان 1 "
                                "و n^2-1 اند")
            return format(c1 * c2 % (n * n), "x")
        if action == "mulscalar":
            if len(a) != 4:
                raise EvalError("homomorphic: mulscalar متن رمزشده، "
                                "اسکالر و n می‌خواهد: c = "
                                "homomorphic('mulscalar', c1, 7, "
                                "key.n)")
            c = integer(a[1], "متن رمزشده")
            k = integer(a[2], "اسکالر")
            n = integer(a[3], "n")
            if n <= 1 or not 0 < c < n * n:
                raise EvalError("homomorphic: متن رمزشده میان 1 و "
                                "n^2-1 است")
            if k < 0:
                c = pow(c, -1, n * n)
                k = -k
            return format(pow(c, k, n * n), "x")
        raise EvalError("homomorphic: عمل یکی از 'keygen' و 'encrypt' "
                        "و 'decrypt' و 'add' و 'mulscalar' است")

    return {"homomorphic": (
        homomorphic,
        "key = homomorphic('keygen', 1024) / c = homomorphic("
        "'encrypt', m, key.n) / c = homomorphic('add', c1, c2, "
        "key.n) / m = homomorphic('decrypt', c, key.n, key.lambda, "
        "key.mu)\n"
        "رمز هم‌ریخت جمعی پاییه: ضرب دو متن رمزشده جمع متن‌های آشکار "
        "را می‌دهد و توان اسکالر (mulscalar) ضرب در اسکالر را، بی‌آنکه "
        "کلید خصوصی لازم باشد. پیام عدد صحیح پیمانهٔ n است و منفی‌ها "
        "پیمانه‌ای پیچیده می‌شوند. بذر keygen و encrypt فقط آزمونی "
        "است.\n"
        "مثال: key = homomorphic('keygen', 512); "
        "c1 = homomorphic('encrypt', 7, key.n); "
        "c2 = homomorphic('encrypt', 35, key.n); "
        "m = homomorphic('decrypt', homomorphic('add', c1, c2, "
        "key.n), key.n, key.lambda, key.mu);",
        (-1, 1), "رمزنگاری و امنیت داده")}
