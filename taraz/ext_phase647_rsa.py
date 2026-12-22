"""Phase 647: RSA public-key encryption (rsa).

Key generation by Miller-Rabin prime search (e = 65537), message
encryption with RSAES-OAEP using SHA-256 and MGF1-SHA256 (PKCS#1
v2.2), decryption with CRT-free pow(c, d, n) but with a blinding-free
constant-shape OAEP decode that reports one generic error.  Raw
textbook actions ('encryptraw'/'decryptraw' on integers) exist for
teaching and hand-checkable vectors; they are not safe for real data.
Keys travel as hex strings in a struct because doubles cannot hold
them.  An optional seed makes key generation reproducible for tests;
a seeded key is predictable and must never protect real data.
"""
import hashlib
import secrets


def _is_probable_prime(n, rng, rounds=24):
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for _ in range(rounds):
        a = 2 + rng.randbelow(n - 3) if hasattr(rng, "randbelow") \
            else rng.randrange(2, n - 1)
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


def _gen_prime(bits, rng, e):
    while True:
        cand = rng.getrandbits(bits) | (1 << (bits - 1)) | 1
        if (cand - 1) % e == 0:
            continue
        if _is_probable_prime(cand, rng):
            return cand


def _mgf1(seed, length):
    out, counter = b"", 0
    while len(out) < length:
        out += hashlib.sha256(
            seed + counter.to_bytes(4, "big")).digest()
        counter += 1
    return out[:length]


def _oaep_encode(msg, k, rng):
    hlen = 32
    if len(msg) > k - 2 * hlen - 2:
        return None
    lhash = hashlib.sha256(b"").digest()
    ps = bytes(k - len(msg) - 2 * hlen - 2)
    db = lhash + ps + b"\x01" + msg
    seed = bytes(rng.getrandbits(8) for _ in range(hlen)) \
        if hasattr(rng, "getrandbits") and not isinstance(
            rng, secrets.SystemRandom) else secrets.token_bytes(hlen)
    masked_db = bytes(x ^ y for x, y in zip(db, _mgf1(seed, k - hlen - 1)))
    masked_seed = bytes(x ^ y for x, y in zip(seed, _mgf1(masked_db, hlen)))
    return b"\x00" + masked_seed + masked_db


def _oaep_decode(em):
    hlen = 32
    if len(em) < 2 * hlen + 2 or em[0] != 0:
        return None
    masked_seed, masked_db = em[1:1 + hlen], em[1 + hlen:]
    seed = bytes(x ^ y for x, y in zip(masked_seed, _mgf1(masked_db, hlen)))
    db = bytes(x ^ y for x, y in zip(masked_db, _mgf1(seed, len(masked_db))))
    if db[:hlen] != hashlib.sha256(b"").digest():
        return None
    rest = db[hlen:]
    idx = rest.find(b"\x01")
    if idx < 0 or any(rest[:idx]):
        return None
    return rest[idx + 1:]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def text(v, what):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"rsa: {what} باید رشته باشد")
        return t

    def integer(v, what):
        t = H["text_of"](v)
        if t is not None:
            s = t.strip().lower()
            if s.startswith("0x"):
                s = s[2:]
            if not s or any(c not in "0123456789abcdef" for c in s):
                raise EvalError(f"rsa: {what} باید عدد یا رشتهٔ "
                                "هگزادسیمال باشد")
            return int(s, 16)
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"rsa: {what} باید عدد یا رشتهٔ "
                            "هگزادسیمال باشد") from None
        if x != int(x) or abs(x) > 2 ** 53:
            raise EvalError(f"rsa: {what} عدد صحیح دقیق نیست؛ برای "
                            "عددهای بزرگ رشتهٔ هگزادسیمال بدهید")
        return int(x)

    def keygen(bits, seed):
        if bits < 256 or bits > 4096 or bits % 2:
            raise EvalError("rsa: اندازهٔ کلید زوج و میان 256 و 4096 "
                            "بیت است")
        if seed is None:
            rng = secrets.SystemRandom()
        else:
            import random
            rng = random.Random(seed)
        e = 65537
        while True:
            p = _gen_prime(bits // 2, rng, e)
            q = _gen_prime(bits // 2, rng, e)
            if p == q:
                continue
            n = p * q
            if n.bit_length() != bits:
                continue
            phi = (p - 1) * (q - 1)
            d = pow(e, -1, phi)
            break
        fields = ["n", "e", "d", "p", "q", "bits"]
        row = {"n": format(n, "x"), "e": format(e, "x"),
               "d": format(d, "x"), "p": format(p, "x"),
               "q": format(q, "x"), "bits": num(bits)}
        return StructArray(fields, [[row]])

    def rsa(it, a):
        if not a:
            raise EvalError("rsa عمل می‌خواهد: key = rsa('keygen', 2048)")
        action = text(a[0], "عمل").strip().lower()
        if action == "keygen":
            if len(a) not in (1, 2, 3):
                raise EvalError("rsa: keygen یک تا سه ورودی می‌خواهد: "
                                "key = rsa('keygen', 2048) یا با بذر "
                                "آزمونی rsa('keygen', 512, 42)")
            bits = 2048
            if len(a) >= 2:
                bits = integer(a[1], "اندازهٔ کلید")
            seed = None
            if len(a) == 3:
                seed = integer(a[2], "بذر")
            return keygen(bits, seed)
        if action in ("encrypt", "decrypt"):
            if len(a) != 4:
                raise EvalError(
                    "rsa: encrypt سه ورودی پس از عمل می‌خواهد: "
                    "c = rsa('encrypt', text, eHex, nHex) و "
                    "p = rsa('decrypt', cipherHex, dHex, nHex)")
            exp = integer(a[2], "نما")
            n = integer(a[3], "پیمانه n")
            if n <= 0 or exp <= 0:
                raise EvalError("rsa: پیمانه و نما مثبت‌اند")
            k = (n.bit_length() + 7) // 8
            if action == "encrypt":
                msg = text(a[1], "متن آشکار").encode("utf-8")
                import random
                em = _oaep_encode(msg, k, random.Random())
                if em is None:
                    raise EvalError(
                        "rsa: متن برای این کلید بلند است؛ سقف OAEP با "
                        "SHA-256 برابر k-66 بایت است")
                return format(pow(int.from_bytes(em, "big"), exp, n),
                              "0{}x".format(2 * k))
            c = integer(a[1], "متن رمزشده")
            if not 0 <= c < n:
                raise EvalError("rsa: متن رمزشده بیرون از بازهٔ پیمانه است")
            em = pow(c, exp, n).to_bytes(k, "big")
            msg = _oaep_decode(em)
            if msg is None:
                raise EvalError("rsa: رمزگشایی OAEP ناکام ماند؛ کلید "
                                "یا متن رمزشده خطاست")
            try:
                return msg.decode("utf-8")
            except UnicodeDecodeError:
                raise EvalError("rsa: متن رمزگشایی‌شده UTF-8 معتبر "
                                "نیست") from None
        if action in ("encryptraw", "decryptraw"):
            if len(a) != 4:
                raise EvalError(
                    "rsa: عمل خام سه ورودی پس از عمل می‌خواهد: "
                    "c = rsa('encryptraw', m, e, n) (آموزشی، ناامن)")
            m = integer(a[1], "پیام")
            exp = integer(a[2], "نما")
            n = integer(a[3], "پیمانه n")
            if n <= 1 or exp <= 0 or not 0 <= m < n:
                raise EvalError("rsa: باید 0 <= m < n و نما مثبت باشد")
            r = pow(m, exp, n)
            return format(r, "x") if H["text_of"](a[1]) is not None \
                or r > 2 ** 53 else num(r)
        raise EvalError("rsa: عمل یکی از 'keygen' و 'encrypt' و "
                        "'decrypt' و 'encryptraw' و 'decryptraw' است")

    return {"rsa": (
        rsa,
        "key = rsa('keygen', bits) / c = rsa('encrypt', text, key.e, "
        "key.n) / p = rsa('decrypt', c, key.d, key.n)\n"
        "رمز کلید عمومی RSA با لایه‌بندی OAEP و SHA-256؛ کلیدها رشتهٔ "
        "هگزادسیمال در ساختار key اند (n و e عمومی، d و p و q خصوصی). "
        "بذر اختیاری سوم در keygen فقط برای آزمون تکرارپذیر است و کلید "
        "بذردار قابل پیش‌بینی است. عمل‌های 'encryptraw' و 'decryptraw' "
        "RSA خام کتابی روی عدد صحیح‌اند و برای دادهٔ واقعی ناامن‌اند.\n"
        "مثال: key = rsa('keygen', 1024); "
        "c = rsa('encrypt', 'salam', key.e, key.n); "
        "p = rsa('decrypt', c, key.d, key.n);",
        (-1, 1), "رمزنگاری و امنیت داده")}
