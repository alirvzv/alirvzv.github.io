"""Phase 648: elliptic-curve arithmetic (ecc).

Short Weierstrass curves y^2 = x^3 + a*x + b over Fp.  Small-curve
actions work on numeric points [x y] (infinity is [Inf Inf]) so
textbook examples check by hand; named-curve actions (secp256k1 and
prime256v1/P-256) work on hex strings and provide key generation,
public-key derivation and ECDH with on-curve validation of the peer
point (invalid-curve guard).  Scalar multiplication is double-and-add.
Educational implementation: not constant-time.
"""
import secrets

_CURVES = {
    "secp256k1": {
        "p": 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F,
        "a": 0,
        "b": 7,
        "gx": 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
        "gy": 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8,
        "n": 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141,
    },
    "prime256v1": {
        "p": 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF,
        "a": 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFC,
        "b": 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B,
        "gx": 0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
        "gy": 0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5,
        "n": 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551,
    },
}
_ALIASES = {"p256": "prime256v1", "nistp256": "prime256v1",
            "secp256r1": "prime256v1"}


def _add(P, Q, a, p):
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2 and (y1 + y2) % p == 0:
        return None
    if P == Q:
        if y1 % p == 0:
            return None
        lam = (3 * x1 * x1 + a) * pow(2 * y1, -1, p) % p
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, p) % p
    x3 = (lam * lam - x1 - x2) % p
    y3 = (lam * (x1 - x3) - y1) % p
    return (x3, y3)


def _mul(k, P, a, p):
    R = None
    while k:
        if k & 1:
            R = _add(R, P, a, p)
        P = _add(P, P, a, p)
        k >>= 1
    return R


def _on_curve(P, a, b, p):
    if P is None:
        return True
    x, y = P
    return (y * y - (x * x * x + a * x + b)) % p == 0


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    multi_out = H["multi_out"]

    def num(x):
        return np.array([[float(x)]])

    def text(v, what):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"ecc: {what} باید رشته باشد")
        return t

    def integer(v, what):
        t = H["text_of"](v)
        if t is not None:
            s = t.strip().lower()
            if s.startswith("0x"):
                s = s[2:]
            if not s or any(c not in "0123456789abcdef" for c in s):
                raise EvalError(f"ecc: {what} باید عدد یا رشتهٔ "
                                "هگزادسیمال باشد")
            return int(s, 16)
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"ecc: {what} باید عدد یا رشتهٔ "
                            "هگزادسیمال باشد") from None
        if x != int(x) or abs(x) > 2 ** 53:
            raise EvalError(f"ecc: {what} عدد صحیح دقیق نیست؛ برای "
                            "عددهای بزرگ رشتهٔ هگزادسیمال بدهید")
        return int(x)

    def point(v, what="نقطه"):
        arr = H["as_array"](v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError(f"ecc: {what} بردار عددی [x y] است")
        arr = np.asarray(arr, dtype=float).ravel()
        if arr.size != 2:
            raise EvalError(f"ecc: {what} بردار عددی [x y] است")
        if np.all(np.isinf(arr)):
            return None
        if not np.all(np.isfinite(arr)) or np.any(arr != np.round(arr)):
            raise EvalError(f"ecc: مختصات {what} عدد صحیح‌اند؛ نقطهٔ "
                            "بی‌نهایت [Inf Inf] است")
        return int(arr[0]), int(arr[1])

    def point_out(P):
        if P is None:
            return np.array([[np.inf, np.inf]])
        return np.array([[float(P[0]), float(P[1])]])

    def curve(v):
        name = text(v, "نام خم").strip().lower()
        name = _ALIASES.get(name, name)
        if name not in _CURVES:
            raise EvalError("ecc: خم نام‌دار یکی از 'secp256k1' و "
                            "'prime256v1' است")
        return name, _CURVES[name]

    def ecc(it, a):
        if not a:
            raise EvalError("ecc عمل می‌خواهد: P2 = ecc('mul', 2, "
                            "[5 1], 2, 17)")
        action = text(a[0], "عمل").strip().lower()
        if action == "add":
            if len(a) != 5:
                raise EvalError("ecc: add چهار ورودی پس از عمل "
                                "می‌خواهد: R = ecc('add', P, Q, a, p)")
            P, Q = point(a[1]), point(a[2])
            av, p = integer(a[3], "a"), integer(a[4], "p")
            if p <= 3:
                raise EvalError("ecc: پیمانهٔ p اول و بزرگ‌تر از 3 است")
            return point_out(_add(
                None if P is None else (P[0] % p, P[1] % p),
                None if Q is None else (Q[0] % p, Q[1] % p), av % p, p))
        if action == "mul":
            if len(a) != 5:
                raise EvalError("ecc: mul چهار ورودی پس از عمل "
                                "می‌خواهد: R = ecc('mul', k, P, a, p)")
            k = integer(a[1], "اسکالر k")
            P = point(a[2])
            av, p = integer(a[3], "a"), integer(a[4], "p")
            if p <= 3 or k < 0:
                raise EvalError("ecc: p بزرگ‌تر از 3 و k نامنفی است")
            if P is None:
                return point_out(None)
            return point_out(_mul(k, (P[0] % p, P[1] % p), av % p, p))
        if action == "oncurve":
            if len(a) != 5:
                raise EvalError("ecc: oncurve چهار ورودی پس از عمل "
                                "می‌خواهد: ok = ecc('oncurve', P, a, "
                                "b, p)")
            P = point(a[1])
            av, bv, p = (integer(a[2], "a"), integer(a[3], "b"),
                         integer(a[4], "p"))
            if p <= 3:
                raise EvalError("ecc: پیمانهٔ p بزرگ‌تر از 3 است")
            return H["logical_scalar"](_on_curve(P, av, bv, p))
        if action == "order":
            if len(a) != 5:
                raise EvalError("ecc: order چهار ورودی پس از عمل "
                                "می‌خواهد: n = ecc('order', P, a, b, p)")
            P = point(a[1])
            av, bv, p = (integer(a[2], "a"), integer(a[3], "b"),
                         integer(a[4], "p"))
            if p <= 3 or p > 10 ** 7:
                raise EvalError("ecc: order برای خم‌های کوچک آموزشی "
                                "است (p تا 1e7)")
            if P is None:
                return num(1)
            if not _on_curve(P, av, bv, p):
                raise EvalError("ecc: نقطه روی خم نیست")
            R, n = P, 1
            while R is not None:
                R = _add(R, P, av % p, p)
                n += 1
                if n > 4 * p + 10:
                    raise EvalError("ecc: مرتبه یافت نشد؛ p اول است؟")
            return num(n)
        if action in ("keygen", "pubkey", "ecdh"):
            if action == "keygen":
                if len(a) not in (2, 3):
                    raise EvalError("ecc: keygen نام خم و بذر اختیاری "
                                    "آزمونی می‌خواهد: key = "
                                    "ecc('keygen', 'secp256k1')")
                name, cv = curve(a[1])
                if len(a) == 3:
                    import random
                    rng = random.Random(integer(a[2], "بذر"))
                    priv = 1 + rng.randrange(cv["n"] - 1)
                else:
                    priv = 1 + secrets.randbelow(cv["n"] - 1)
            elif action == "pubkey":
                if len(a) != 3:
                    raise EvalError("ecc: pubkey کلید خصوصی هگزادسیمال "
                                    "و نام خم می‌خواهد: pub = "
                                    "ecc('pubkey', privHex, "
                                    "'secp256k1')")
                priv = integer(a[1], "کلید خصوصی")
                name, cv = curve(a[2])
                if not 1 <= priv < cv["n"]:
                    raise EvalError("ecc: کلید خصوصی میان 1 و n-1 است")
            else:  # ecdh
                if len(a) != 5:
                    raise EvalError("ecc: ecdh کلید خصوصی، مختصات "
                                    "عمومی طرف مقابل و نام خم "
                                    "می‌خواهد: s = ecc('ecdh', "
                                    "privHex, pubXHex, pubYHex, "
                                    "'secp256k1')")
                priv = integer(a[1], "کلید خصوصی")
                name, cv = curve(a[4])
                if not 1 <= priv < cv["n"]:
                    raise EvalError("ecc: کلید خصوصی میان 1 و n-1 است")
                peer = (integer(a[2], "pubX"), integer(a[3], "pubY"))
                if not (0 <= peer[0] < cv["p"]
                        and 0 <= peer[1] < cv["p"]) or not _on_curve(
                            peer, cv["a"], cv["b"], cv["p"]):
                    raise EvalError("ecc: نقطهٔ عمومی طرف مقابل روی "
                                    "خم نیست")
                shared = _mul(priv, peer, cv["a"], cv["p"])
                if shared is None:
                    raise EvalError("ecc: راز مشترک نقطهٔ بی‌نهایت شد")
                return format(shared[0], "064x")
            pub = _mul(priv, (cv["gx"], cv["gy"]), cv["a"], cv["p"])
            fields = ["curve", "priv", "pubX", "pubY"]
            row = {"curve": name, "priv": format(priv, "064x"),
                   "pubX": format(pub[0], "064x"),
                   "pubY": format(pub[1], "064x")}
            return StructArray(fields, [[row]])
        raise EvalError("ecc: عمل یکی از 'add' و 'mul' و 'oncurve' و "
                        "'order' و 'keygen' و 'pubkey' و 'ecdh' است")

    return {"ecc": (
        ecc,
        "R = ecc('mul', k, P, a, p) / key = ecc('keygen', 'secp256k1') "
        "/ s = ecc('ecdh', privHex, pubXHex, pubYHex, 'secp256k1')\n"
        "حساب خم بیضوی y^2 = x^3 + a*x + b روی میدان Fp: جمع و ضرب "
        "اسکالر و آزمون روی‌خم و مرتبهٔ نقطه برای خم‌های کوچک با نقطهٔ "
        "عددی [x y] (بی‌نهایت [Inf Inf])، و ساخت کلید و ECDH روی "
        "secp256k1 و prime256v1 با رشتهٔ هگزادسیمال و وارسی روی‌خم "
        "نقطهٔ طرف مقابل. بذر keygen فقط آزمونی است.\n"
        "مثال: P = [5 1]; R = ecc('mul', 2, P, 2, 17); "
        "key = ecc('keygen', 'prime256v1');",
        (-1, 1), "رمزنگاری و امنیت داده")}
