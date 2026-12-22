"""Phase 650: digital signatures (digitalsign): Ed25519 + ECDSA.

Ed25519 per RFC 8032 (pure Python twisted-Edwards arithmetic,
SHA-512, deterministic nonce from the hashed seed).  ECDSA over
prime256v1 with RFC 6979 deterministic nonces (HMAC-SHA256) and
low-s normalisation, so signing never depends on a random source --
the failure mode that leaked real-world ECDSA keys.  Verification
rejects out-of-range scalars and off-curve public keys.  Keys and
signatures travel as hex strings.
"""
import hashlib
import hmac as _hmac
import secrets

# ---- Ed25519 constants (RFC 8032) ----
_Q = 2 ** 255 - 19
_L = 2 ** 252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, -1, _Q)) % _Q
_I = pow(2, (_Q - 1) // 4, _Q)


def _xrecover(y):
    xx = (y * y - 1) * pow(_D * y * y + 1, -1, _Q) % _Q
    x = pow(xx, (_Q + 3) // 8, _Q)
    if (x * x - xx) % _Q != 0:
        x = x * _I % _Q
    if x % 2 != 0:
        x = _Q - x
    return x


_BY = 4 * pow(5, -1, _Q) % _Q
_B = (_xrecover(_BY), _BY)


def _ed_add(P, Q):
    x1, y1 = P
    x2, y2 = Q
    t = _D * x1 * x2 * y1 * y2 % _Q
    x3 = (x1 * y2 + x2 * y1) * pow(1 + t, -1, _Q) % _Q
    y3 = (y1 * y2 + x1 * x2) * pow(1 - t, -1, _Q) % _Q
    return x3, y3


def _ed_mul(P, e):
    if e == 0:
        return 0, 1
    Q = _ed_mul(P, e // 2)
    Q = _ed_add(Q, Q)
    if e & 1:
        Q = _ed_add(Q, P)
    return Q


def _ed_encode(P):
    x, y = P
    bits = [(y >> i) & 1 for i in range(255)] + [x & 1]
    return bytes(sum(bits[i * 8 + j] << j for j in range(8))
                 for i in range(32))


def _ed_decode(data):
    if len(data) != 32:
        return None
    y = int.from_bytes(data, "little") & ((1 << 255) - 1)
    sign = data[31] >> 7
    if y >= _Q:
        return None
    x = _xrecover(y)
    if x & 1 != sign:
        x = _Q - x
    # confirm on curve: -x^2 + y^2 = 1 + d x^2 y^2
    if (-x * x + y * y - 1 - _D * x * x * y * y) % _Q != 0:
        return None
    return x, y


def _ed_keypair(seed):
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a, h[32:], _ed_encode(_ed_mul(_B, a))


# ---- ECDSA prime256v1 ----
_P256 = {
    "p": 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF,
    "a": 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFC,
    "b": 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B,
    "gx": 0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
    "gy": 0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5,
    "n": 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551,
}


def _ec_add(P, Q):
    p, a = _P256["p"], _P256["a"]
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2 and (y1 + y2) % p == 0:
        return None
    if P == Q:
        if y1 == 0:
            return None
        lam = (3 * x1 * x1 + a) * pow(2 * y1, -1, p) % p
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, p) % p
    x3 = (lam * lam - x1 - x2) % p
    return x3, (lam * (x1 - x3) - y1) % p


def _ec_mul(k, P):
    R = None
    while k:
        if k & 1:
            R = _ec_add(R, P)
        P = _ec_add(P, P)
        k >>= 1
    return R


def _rfc6979_k(priv, h1):
    n = _P256["n"]
    bx = priv.to_bytes(32, "big")
    bh = (int.from_bytes(h1, "big") % n).to_bytes(32, "big")
    v, k = b"\x01" * 32, b"\x00" * 32
    k = _hmac.new(k, v + b"\x00" + bx + bh, hashlib.sha256).digest()
    v = _hmac.new(k, v, hashlib.sha256).digest()
    k = _hmac.new(k, v + b"\x01" + bx + bh, hashlib.sha256).digest()
    v = _hmac.new(k, v, hashlib.sha256).digest()
    while True:
        v = _hmac.new(k, v, hashlib.sha256).digest()
        cand = int.from_bytes(v, "big")
        if 1 <= cand < n:
            return cand
        k = _hmac.new(k, v + b"\x00", hashlib.sha256).digest()
        v = _hmac.new(k, v, hashlib.sha256).digest()


def register(H):
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def text(v, what):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"digitalsign: {what} باید رشته باشد")
        return t

    def hexbytes(v, what, length=None):
        t = text(v, what).strip().lower()
        if t.startswith("0x"):
            t = t[2:]
        if len(t) % 2 or not t or any(c not in "0123456789abcdef"
                                       for c in t):
            raise EvalError(f"digitalsign: {what} باید رشتهٔ "
                            "هگزادسیمال باشد")
        raw = bytes.fromhex(t)
        if length is not None and len(raw) != length:
            raise EvalError(f"digitalsign: {what} باید {length} بایت "
                            f"({2 * length} نویسهٔ هگزادسیمال) باشد")
        return raw

    def integer(v, what):
        t = H["text_of"](v)
        if t is None:
            return _num_int(v, what)
        s = t.strip().lower()
        if s.startswith("0x"):
            s = s[2:]
        if not s or any(c not in "0123456789abcdef" for c in s):
            raise EvalError(f"digitalsign: {what} باید عدد یا رشتهٔ "
                            "هگزادسیمال باشد")
        return int(s, 16)

    def _num_int(v, what):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"digitalsign: {what} باید عدد یا رشتهٔ "
                            "هگزادسیمال باشد") from None
        if x != int(x) or abs(x) > 2 ** 53:
            raise EvalError(f"digitalsign: {what} عدد صحیح دقیق نیست")
        return int(x)

    def digitalsign(it, a):
        if not a:
            raise EvalError("digitalsign عمل می‌خواهد: key = "
                            "digitalsign('ed25519keygen')")
        action = text(a[0], "عمل").strip().lower()
        if action == "ed25519keygen":
            if len(a) not in (1, 2):
                raise EvalError("digitalsign: ed25519keygen بذر "
                                "32 بایتی اختیاری می‌خواهد")
            seed = hexbytes(a[1], "بذر", 32) if len(a) == 2 \
                else secrets.token_bytes(32)
            _, _, pub = _ed_keypair(seed)
            fields = ["seed", "pub", "algorithm"]
            row = {"seed": seed.hex(), "pub": pub.hex(),
                   "algorithm": "Ed25519"}
            return StructArray(fields, [[row]])
        if action == "ed25519sign":
            if len(a) != 3:
                raise EvalError("digitalsign: ed25519sign پیام و بذر "
                                "می‌خواهد: sig = digitalsign("
                                "'ed25519sign', msg, key.seed)")
            msg = text(a[1], "پیام").encode("utf-8")
            seed = hexbytes(a[2], "بذر", 32)
            scalar, prefix, pub = _ed_keypair(seed)
            r = int.from_bytes(
                hashlib.sha512(prefix + msg).digest(), "little") % _L
            r_enc = _ed_encode(_ed_mul(_B, r))
            k = int.from_bytes(hashlib.sha512(
                r_enc + pub + msg).digest(), "little") % _L
            s = (r + k * scalar) % _L
            return (r_enc + s.to_bytes(32, "little")).hex()
        if action == "ed25519verify":
            if len(a) != 4:
                raise EvalError("digitalsign: ed25519verify پیام، "
                                "امضا و کلید عمومی می‌خواهد")
            msg = text(a[1], "پیام").encode("utf-8")
            sig = hexbytes(a[2], "امضا", 64)
            pub = hexbytes(a[3], "کلید عمومی", 32)
            r_enc, s = sig[:32], int.from_bytes(sig[32:], "little")
            if s >= _L:
                return H["logical_scalar"](False)
            r_point = _ed_decode(r_enc)
            a_point = _ed_decode(pub)
            if r_point is None or a_point is None:
                return H["logical_scalar"](False)
            k = int.from_bytes(hashlib.sha512(
                r_enc + pub + msg).digest(), "little") % _L
            lhs = _ed_mul(_B, s)
            rhs = _ed_add(r_point, _ed_mul(a_point, k))
            return H["logical_scalar"](lhs == rhs)
        if action == "ecdsakeygen":
            if len(a) not in (1, 2):
                raise EvalError("digitalsign: ecdsakeygen بذر عددی "
                                "اختیاری آزمونی می‌خواهد")
            if len(a) == 2:
                import random
                rng = random.Random(_num_int(a[1], "بذر"))
                priv = 1 + rng.randrange(_P256["n"] - 1)
            else:
                priv = 1 + secrets.randbelow(_P256["n"] - 1)
            pub = _ec_mul(priv, (_P256["gx"], _P256["gy"]))
            fields = ["priv", "pubX", "pubY", "algorithm"]
            row = {"priv": format(priv, "064x"),
                   "pubX": format(pub[0], "064x"),
                   "pubY": format(pub[1], "064x"),
                   "algorithm": "ECDSA prime256v1"}
            return StructArray(fields, [[row]])
        if action == "ecdsasign":
            if len(a) != 3:
                raise EvalError("digitalsign: ecdsasign پیام و کلید "
                                "خصوصی می‌خواهد: sig = digitalsign("
                                "'ecdsasign', msg, key.priv)")
            msg = text(a[1], "پیام").encode("utf-8")
            priv = integer(a[2], "کلید خصوصی")
            n = _P256["n"]
            if not 1 <= priv < n:
                raise EvalError("digitalsign: کلید خصوصی میان 1 و "
                                "n-1 است")
            h1 = hashlib.sha256(msg).digest()
            z = int.from_bytes(h1, "big")
            k = _rfc6979_k(priv, h1)
            r = _ec_mul(k, (_P256["gx"], _P256["gy"]))[0] % n
            s = pow(k, -1, n) * (z + r * priv) % n
            if s > n // 2:
                s = n - s
            fields = ["r", "s"]
            row = {"r": format(r, "064x"), "s": format(s, "064x")}
            return StructArray(fields, [[row]])
        if action == "ecdsaverify":
            if len(a) != 6:
                raise EvalError("digitalsign: ecdsaverify پیام، r، "
                                "s و مختصات کلید عمومی می‌خواهد")
            msg = text(a[1], "پیام").encode("utf-8")
            r, s = integer(a[2], "r"), integer(a[3], "s")
            pub = (integer(a[4], "pubX"), integer(a[5], "pubY"))
            n, p = _P256["n"], _P256["p"]
            if not (1 <= r < n and 1 <= s < n):
                return H["logical_scalar"](False)
            if not (0 <= pub[0] < p and 0 <= pub[1] < p) or \
                    (pub[1] ** 2 - (pub[0] ** 3 + _P256["a"] * pub[0]
                                    + _P256["b"])) % p != 0:
                return H["logical_scalar"](False)
            z = int.from_bytes(hashlib.sha256(msg).digest(), "big")
            w = pow(s, -1, n)
            point = _ec_add(_ec_mul(z * w % n,
                                    (_P256["gx"], _P256["gy"])),
                            _ec_mul(r * w % n, pub))
            if point is None:
                return H["logical_scalar"](False)
            return H["logical_scalar"](point[0] % n == r)
        raise EvalError("digitalsign: عمل یکی از 'ed25519keygen' و "
                        "'ed25519sign' و 'ed25519verify' و "
                        "'ecdsakeygen' و 'ecdsasign' و "
                        "'ecdsaverify' است")

    return {"digitalsign": (
        digitalsign,
        "key = digitalsign('ed25519keygen') / sig = digitalsign("
        "'ed25519sign', msg, key.seed) / ok = digitalsign("
        "'ed25519verify', msg, sig, key.pub)\n"
        "امضای دیجیتال Ed25519 (RFC 8032) و ECDSA روی prime256v1 با "
        "نونس قطعی RFC 6979 و نرمال‌سازی low-s؛ کلید و امضا رشتهٔ "
        "هگزادسیمال‌اند و وارسی، اسکالر بیرون از بازه و کلید عمومی "
        "بیرون از خم را رد می‌کند. عمل‌های ecdsa با پیشوند ecdsa "
        "می‌آیند: ecdsakeygen و ecdsasign و ecdsaverify.\n"
        "مثال: key = digitalsign('ed25519keygen'); "
        "sig = digitalsign('ed25519sign', 'salam', key.seed); "
        "ok = digitalsign('ed25519verify', 'salam', sig, key.pub);",
        (-1, 1), "رمزنگاری و امنیت داده")}
