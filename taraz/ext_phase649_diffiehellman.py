"""Phase 649: Diffie-Hellman key exchange (diffiehellman).

Two layers.  Numeric form diffiehellman(p, g, privA, privB) works
the textbook exchange on small numbers and returns the shared secret
plus both public values, so the classic p=23 example checks by hand.
Hex form uses the RFC 3526 2048-bit MODP safe-prime group (generator
2); the prime is computed from its defining formula
p = 2^2048 - 2^1984 - 1 + 2^64*(floor(2^1918*pi) + 124476)
with integer Machin-series pi, never typed as 512 hex digits.
Peer public values are validated: range plus membership of the
order-q subgroup (small-subgroup confinement guard).  A seed makes
key generation reproducible for tests only.
"""
import secrets


def _rfc3526_p():
    def arctan_inv(x, scale):
        total, term, x2, k, sign = 0, scale // x, x * x, 1, 1
        while term:
            total += sign * (term // (2 * k - 1))
            term //= x2
            sign, k = -sign, k + 1
        return total

    scale = 1 << 2200
    pi_scaled = 16 * arctan_inv(5, scale) - 4 * arctan_inv(239, scale)
    return (2 ** 2048 - 2 ** 1984 - 1
            + 2 ** 64 * ((pi_scaled >> (2200 - 1918)) + 124476))


_P = _rfc3526_p()
_G = 2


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
            raise EvalError(f"diffiehellman: {what} باید رشته باشد")
        return t

    def integer(v, what):
        t = H["text_of"](v)
        if t is not None:
            s = t.strip().lower()
            if s.startswith("0x"):
                s = s[2:]
            if not s or any(c not in "0123456789abcdef" for c in s):
                raise EvalError(f"diffiehellman: {what} باید عدد یا "
                                "رشتهٔ هگزادسیمال باشد")
            return int(s, 16)
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"diffiehellman: {what} باید عدد یا "
                            "رشتهٔ هگزادسیمال باشد") from None
        if x != int(x) or abs(x) > 2 ** 53:
            raise EvalError(f"diffiehellman: {what} عدد صحیح دقیق "
                            "نیست؛ رشتهٔ هگزادسیمال بدهید")
        return int(x)

    def diffiehellman(it, a):
        if not a:
            raise EvalError("diffiehellman ورودی می‌خواهد: "
                            "[s, info] = diffiehellman(23, 5, 6, 15)")
        if H["text_of"](a[0]) is None:
            if len(a) != 4:
                raise EvalError("diffiehellman: صورت عددی چهار ورودی "
                                "می‌خواهد: [s, info] = "
                                "diffiehellman(p, g, privA, privB)")
            p, g = integer(a[0], "p"), integer(a[1], "g")
            priv_a, priv_b = integer(a[2], "کلید خصوصی A"), \
                integer(a[3], "کلید خصوصی B")
            if p <= 3 or not 1 < g < p or priv_a < 1 or priv_b < 1:
                raise EvalError("diffiehellman: باید p > 3 و "
                                "1 < g < p و کلیدهای خصوصی مثبت باشند")
            pub_a = pow(g, priv_a, p)
            pub_b = pow(g, priv_b, p)
            shared = pow(pub_b, priv_a, p)
            fields = ["p", "g", "pubA", "pubB", "shared"]
            row = {"p": num(p), "g": num(g), "pubA": num(pub_a),
                   "pubB": num(pub_b), "shared": num(shared)}
            return multi_out(it, [num(shared),
                                  StructArray(fields, [[row]])])
        action = text(a[0], "عمل").strip().lower()
        if action == "params":
            if len(a) != 1:
                raise EvalError("diffiehellman: params ورودی دیگری "
                                "نمی‌خواهد")
            fields = ["p", "g", "bits", "group"]
            row = {"p": format(_P, "x"), "g": num(_G),
                   "bits": num(2048), "group": "RFC 3526 MODP-2048"}
            return StructArray(fields, [[row]])
        if action == "keygen":
            if len(a) not in (1, 2):
                raise EvalError("diffiehellman: keygen بذر اختیاری "
                                "آزمونی می‌خواهد: key = "
                                "diffiehellman('keygen')")
            if len(a) == 2:
                import random
                rng = random.Random(integer(a[1], "بذر"))
                priv = 2 + rng.randrange(_P - 3)
            else:
                priv = 2 + secrets.randbelow(_P - 3)
            fields = ["priv", "pub", "p", "g", "bits"]
            row = {"priv": format(priv, "x"),
                   "pub": format(pow(_G, priv, _P), "x"),
                   "p": format(_P, "x"), "g": num(_G),
                   "bits": num(2048)}
            return StructArray(fields, [[row]])
        if action == "shared":
            if len(a) not in (3, 4):
                raise EvalError("diffiehellman: shared کلید خصوصی و "
                                "مقدار عمومی طرف مقابل می‌خواهد: s = "
                                "diffiehellman('shared', privHex, "
                                "peerPubHex)")
            priv = integer(a[1], "کلید خصوصی")
            peer = integer(a[2], "مقدار عمومی طرف مقابل")
            p = integer(a[3], "p") if len(a) == 4 else _P
            if p <= 3 or priv < 1:
                raise EvalError("diffiehellman: p بزرگ‌تر از 3 و "
                                "کلید خصوصی مثبت است")
            if not 2 <= peer <= p - 2:
                raise EvalError("diffiehellman: مقدار عمومی طرف "
                                "مقابل بیرون از بازهٔ مجاز است")
            q = (p - 1) // 2
            if pow(peer, q, p) != 1:
                raise EvalError("diffiehellman: مقدار عمومی طرف "
                                "مقابل در زیرگروه مرتبهٔ q نیست "
                                "(حملهٔ زیرگروه کوچک)")
            return format(pow(peer, priv, p), "x")
        raise EvalError("diffiehellman: عمل یکی از 'params' و "
                        "'keygen' و 'shared' است، یا صورت عددی "
                        "diffiehellman(p, g, privA, privB)")

    return {"diffiehellman": (
        diffiehellman,
        "[s, info] = diffiehellman(p, g, privA, privB) / key = "
        "diffiehellman('keygen') / s = diffiehellman('shared', "
        "privHex, peerPubHex)\n"
        "تبادل کلید دیفی–هلمن: صورت عددی مثال کتابی را با مقادیر "
        "عمومی دو طرف برمی‌گرداند؛ صورت هگزادسیمال روی گروه اول امن "
        "2048 بیتی RFC 3526 با مولد 2 کار می‌کند و مقدار عمومی طرف "
        "مقابل را از نظر بازه و عضویت در زیرگروه مرتبهٔ q وارسی "
        "می‌کند. بذر keygen فقط آزمونی است.\n"
        "مثال: [s, info] = diffiehellman(23, 5, 6, 15); "
        "key = diffiehellman('keygen');",
        (-1, 2), "رمزنگاری و امنیت داده")}
