"""Phase 655: zero-knowledge proofs (zeroknowledge), Schnorr.

Non-interactive Schnorr proof of knowledge of a discrete logarithm
made non-interactive with the Fiat-Shamir transform: public
parameters are a safe prime p = 2q+1 and g of order q; the prover
with secret x (y = g^x mod p) picks nonce r, commits t = g^r,
derives challenge c = SHA256(domain || params || y || t || message)
mod q, and answers s = r - c*x mod q.  Verification checks
g^s * y^c = t (mod p) and recomputes c.  The verifier learns
nothing about x (zero knowledge in the random-oracle model) and a
prover without x cannot forge (soundness by special-soundness
extraction).  Small numeric parameters work for hand-checking; the
default group is the RFC 3526 2048-bit MODP group with hex values.
The nonce is derived deterministically from x and the message
(hedged, RFC 6979 style) so nonce reuse cannot leak x.
"""
import hashlib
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


def _challenge(p, g, y, t, msg, q):
    h = hashlib.sha256()
    h.update(b"taraz-schnorr-v1")
    for v in (p, g, y, t):
        raw = v.to_bytes(max(1, (v.bit_length() + 7) // 8), "big")
        h.update(len(raw).to_bytes(4, "big"))
        h.update(raw)
    h.update(len(msg).to_bytes(4, "big"))
    h.update(msg)
    return int.from_bytes(h.digest(), "big") % q


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def text(v, what):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"zeroknowledge: {what} باید رشته باشد")
        return t

    def integer(v, what):
        t = H["text_of"](v)
        if t is not None:
            s = t.strip().lower()
            if s.startswith("0x"):
                s = s[2:]
            if not s or any(c not in "0123456789abcdef" for c in s):
                raise EvalError(f"zeroknowledge: {what} باید عدد یا "
                                "رشتهٔ هگزادسیمال باشد")
            return int(s, 16)
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"zeroknowledge: {what} باید عدد یا "
                            "رشتهٔ هگزادسیمال باشد") from None
        if x != int(x) or abs(x) > 2 ** 53:
            raise EvalError(f"zeroknowledge: {what} عدد صحیح دقیق "
                            "نیست؛ رشتهٔ هگزادسیمال بدهید")
        return int(x)

    def params(a, idx):
        """(p, g) from optional trailing args at idx, idx+1."""
        if len(a) == idx:
            return _P, _G, True
        if len(a) == idx + 2:
            return integer(a[idx], "p"), integer(a[idx + 1], "g"), False
        raise EvalError("zeroknowledge: پارامترهای گروه یا هیچ‌اند "
                        "(گروه RFC 3526) یا p و g عددی/هگزادسیمال")

    def check_params(p, g):
        if p <= 5 or (p - 1) % 2 or not 1 < g < p:
            raise EvalError("zeroknowledge: باید p اول امن و "
                            "1 < g < p باشد")
        q = (p - 1) // 2
        if pow(g, q, p) != 1 or g == 1:
            raise EvalError("zeroknowledge: g باید مرتبهٔ q داشته "
                            "باشد (g^q = 1 mod p)")
        return q

    def zeroknowledge(it, a):
        if not a:
            raise EvalError("zeroknowledge عمل می‌خواهد: key = "
                            "zeroknowledge('keygen')")
        action = text(a[0], "عمل").strip().lower()
        if action == "keygen":
            # keygen() | keygen(seed) | keygen(p, g, x)
            if len(a) == 1:
                p, g, big = _P, _G, True
                q = check_params(p, g)
                x = 1 + secrets.randbelow(q - 1)
            elif len(a) == 2:
                p, g, big = _P, _G, True
                q = check_params(p, g)
                import random
                rng = random.Random(integer(a[1], "بذر"))
                x = 1 + rng.randrange(q - 1)
            elif len(a) == 4:
                p, g = integer(a[1], "p"), integer(a[2], "g")
                big = p > 2 ** 53
                q = check_params(p, g)
                x = integer(a[3], "راز x")
                if not 1 <= x < q:
                    raise EvalError("zeroknowledge: راز x میان 1 و "
                                    "q-1 است")
            else:
                raise EvalError("zeroknowledge: keygen بی‌ورودی، با "
                                "بذر آزمونی، یا با (p, g, x) است")
            y = pow(g, x, p)
            fmt = (lambda v: format(v, "x")) if big else num
            fields = ["x", "y", "p", "g", "q"]
            row = {"x": fmt(x), "y": fmt(y), "p": fmt(p),
                   "g": fmt(g), "q": fmt(q)}
            return StructArray(fields, [[row]])
        if action == "prove":
            # prove(msg, x) | prove(msg, x, p, g)
            if len(a) not in (3, 5):
                raise EvalError("zeroknowledge: prove پیام و راز x "
                                "می‌خواهد: pr = zeroknowledge("
                                "'prove', msg, key.x) و برای گروه "
                                "کوچک pr = zeroknowledge('prove', "
                                "msg, x, p, g)")
            msg = text(a[1], "پیام").encode("utf-8")
            x = integer(a[2], "راز x")
            p, g, big = params(a, 3)
            q = check_params(p, g)
            if not 1 <= x < q:
                raise EvalError("zeroknowledge: راز x میان 1 و q-1 است")
            y = pow(g, x, p)
            # Deterministic hedged nonce: H(x || msg) mod q.
            h = hashlib.sha256(b"taraz-schnorr-nonce")
            raw = x.to_bytes(max(1, (x.bit_length() + 7) // 8), "big")
            h.update(len(raw).to_bytes(4, "big"))
            h.update(raw)
            h.update(msg)
            r = int.from_bytes(h.digest(), "big") % (q - 1) + 1
            t = pow(g, r, p)
            c = _challenge(p, g, y, t, msg, q)
            s = (r - c * x) % q
            fmt = (lambda v: format(v, "x")) if big else num
            fields = ["t", "c", "s", "y"]
            row = {"t": fmt(t), "c": fmt(c), "s": fmt(s),
                   "y": fmt(y)}
            return StructArray(fields, [[row]])
        if action == "verify":
            # verify(msg, y, t, c, s) | verify(msg, y, t, c, s, p, g)
            if len(a) not in (6, 8):
                raise EvalError("zeroknowledge: verify پیام، y و "
                                "اجزای اثبات (t و c و s) را "
                                "می‌خواهد: ok = zeroknowledge("
                                "'verify', msg, key.y, pr.t, pr.c, "
                                "pr.s)")
            msg = text(a[1], "پیام").encode("utf-8")
            y = integer(a[2], "y")
            t = integer(a[3], "t")
            c = integer(a[4], "c")
            s = integer(a[5], "s")
            p, g, _big = params(a, 6)
            q = check_params(p, g)
            if not (1 < y < p and 1 < t < p and 0 <= c < q
                    and 0 <= s < q):
                return H["logical_scalar"](False)
            if pow(y, q, p) != 1 or pow(t, q, p) != 1:
                return H["logical_scalar"](False)
            if _challenge(p, g, y, t, msg, q) != c:
                return H["logical_scalar"](False)
            return H["logical_scalar"](
                pow(g, s, p) * pow(y, c, p) % p == t)
        raise EvalError("zeroknowledge: عمل یکی از 'keygen' و 'prove' "
                        "و 'verify' است")

    return {"zeroknowledge": (
        zeroknowledge,
        "key = zeroknowledge('keygen') / pr = zeroknowledge('prove', "
        "msg, key.x) / ok = zeroknowledge('verify', msg, key.y, "
        "pr.t, pr.c, pr.s)\n"
        "اثبات دانش صفر شنور با تبدیل فیات–شامیر: اثبات‌کننده دانش "
        "لگاریتم گسستهٔ x را برای y = g^x بی‌آنکه x آشکار شود اثبات "
        "می‌کند؛ چالش از هش SHA-256 تعهد و پیام ساخته می‌شود و وارسی "
        "برابری g^s * y^c = t را می‌سنجد. گروه پیش‌فرض RFC 3526 "
        "2048 بیتی است و با دادن p و g گروه کوچک آموزشی هم کار "
        "می‌کند؛ نونس قطعی از راز و پیام مشتق می‌شود تا بازاستفادهٔ "
        "نونس راز را لو ندهد.\n"
        "مثال: key = zeroknowledge('keygen', 23, 4, 3); "
        "pr = zeroknowledge('prove', 'salam', 3, 23, 4); "
        "ok = zeroknowledge('verify', 'salam', key.y, pr.t, pr.c, "
        "pr.s, 23, 4);",
        (-1, 1), "رمزنگاری و امنیت داده")}
