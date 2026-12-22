"""Phase 955: password hashing (balloon), memory-hard.

The existing passwordhash builtin offers PBKDF2 and scrypt.
This is Balloon hashing (Boneh-Corrigan-Gibbs-Schechter):
salted key stretching that is provably memory-hard, built
only from SHA-256.  The buffer of s blocks is filled by a
hash chain from (password, salt), then t mixing rounds touch
each block together with delta=3 pseudorandomly chosen other
blocks, so an attacker who stores less than the full buffer
pays heavy recomputation -- the property PBKDF2 lacks.
Encoding of hash inputs: every part is length-prefixed
(8-byte big-endian), integers are 8-byte big-endian, a global
counter prefixes every hash call.  Output is a PHC-style
string carrying s, t, salt and hash; 'verify' is constant
time and 'needsrehash' flags parameters below a target so
stored hashes can be upgraded at login.
"""
import base64
import hashlib
import hmac as _hmac
import secrets

_DELTA = 3
_DEFAULT_S = 8192
_DEFAULT_T = 3


def _h(*parts):
    digest = hashlib.sha256()
    for part in parts:
        if isinstance(part, int):
            part = part.to_bytes(8, "big")
        digest.update(len(part).to_bytes(8, "big") + part)
    return digest.digest()


def _balloon(password, salt, space, time_cost):
    cnt = 0
    buf = [b""] * space
    buf[0] = _h(cnt, password, salt)
    cnt += 1
    for i in range(1, space):
        buf[i] = _h(cnt, buf[i - 1])
        cnt += 1
    for round_ in range(time_cost):
        for i in range(space):
            buf[i] = _h(cnt, buf[i - 1], buf[i])
            cnt += 1
            for d in range(_DELTA):
                other = int.from_bytes(
                    _h(cnt, salt, round_, i, d), "big") % space
                cnt += 1
                buf[i] = _h(cnt, buf[i], buf[other])
                cnt += 1
    return buf[-1]


def _b64(raw):
    return base64.b64encode(raw).decode("ascii").rstrip("=")


def _unb64(text):
    return base64.b64decode(text + "=" * (-len(text) % 4),
                             validate=True)


def register(H):
    EvalError = H["EvalError"]

    def text(v, what):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"balloon: {what} باید رشته باشد")
        return t

    def params(s_v, t_v):
        try:
            s = float(H["scalar"](s_v))
            t = float(H["scalar"](t_v))
        except EvalError:
            raise EvalError(
                "balloon: s و t عدد صحیح‌اند") from None
        if s != int(s) or t != int(t) or \
                not 1 <= s <= 2 ** 20 or not 1 <= t <= 1000 or \
                s * t > 2 ** 22:
            raise EvalError(
                "balloon: 1<=s<=2^20 و 1<=t<=1000 و "
                "s*t<=2^22 لازم است")
        return int(s), int(t)

    def parse_encoded(encoded):
        parts = encoded.strip().split("$")
        # ['', 'balloon', 's=..,t=..', salt, hash]
        if len(parts) != 5 or parts[0] != "" or \
                parts[1] != "balloon":
            raise ValueError
        kv = dict(item.split("=", 1)
                  for item in parts[2].split(","))
        s = int(kv["s"])
        t = int(kv["t"])
        salt = _unb64(parts[3])
        digest = _unb64(parts[4])
        if not 1 <= s <= 2 ** 20 or not 1 <= t <= 1000 or \
                s * t > 2 ** 22 or len(digest) != 32 or \
                not 4 <= len(salt) <= 64:
            raise ValueError
        return s, t, salt, digest

    def balloon(it, a):
        if not a:
            raise EvalError(
                "balloon عمل می‌خواهد: h = balloon('hash', pw)")
        action = text(a[0], "عمل").strip().lower()
        if action == "hash":
            if not 2 <= len(a) <= 5:
                raise EvalError(
                    "balloon: hash گذرواژه و s و t و نمک "
                    "هگزادسیمال اختیاری می‌خواهد")
            password = text(a[1], "password").encode("utf-8")
            s, t = _DEFAULT_S, _DEFAULT_T
            if len(a) >= 4:
                s, t = params(a[2], a[3])
            elif len(a) == 3:
                raise EvalError(
                    "balloon: s و t با هم داده می‌شوند")
            if len(a) == 5:
                salt_hex = text(a[4], "salt").strip().lower()
                try:
                    salt = bytes.fromhex(salt_hex)
                except ValueError:
                    raise EvalError(
                        "balloon: نمک هگزادسیمال است") from None
                if not 4 <= len(salt) <= 64:
                    raise EvalError(
                        "balloon: نمک 4 تا 64 بایت است")
            else:
                salt = secrets.token_bytes(16)
            digest = _balloon(password, salt, s, t)
            return (f"$balloon$s={s},t={t}${_b64(salt)}"
                    f"${_b64(digest)}")
        if action == "derive":
            if len(a) != 5:
                raise EvalError(
                    "balloon: derive گذرواژه و نمک هگزادسیمال و "
                    "s و t می‌خواهد")
            password = text(a[1], "password").encode("utf-8")
            try:
                salt = bytes.fromhex(
                    text(a[2], "salt").strip().lower())
            except ValueError:
                raise EvalError(
                    "balloon: نمک هگزادسیمال است") from None
            s, t = params(a[3], a[4])
            return _balloon(password, salt, s, t).hex()
        if action == "verify":
            if len(a) != 3:
                raise EvalError(
                    "balloon: verify گذرواژه و رشتهٔ درهم "
                    "می‌خواهد")
            password = text(a[1], "password").encode("utf-8")
            try:
                s, t, salt, digest = parse_encoded(
                    text(a[2], "encoded"))
            except (ValueError, KeyError):
                raise EvalError(
                    "balloon: رشتهٔ درهم بدقالب است") from None
            candidate = _balloon(password, salt, s, t)
            return H["logical_scalar"](
                _hmac.compare_digest(candidate, digest))
        if action == "needsrehash":
            if len(a) != 4:
                raise EvalError(
                    "balloon: needsrehash رشتهٔ درهم و s و t "
                    "هدف می‌خواهد")
            try:
                s, t, _, _ = parse_encoded(text(a[1], "encoded"))
            except (ValueError, KeyError):
                raise EvalError(
                    "balloon: رشتهٔ درهم بدقالب است") from None
            target_s, target_t = params(a[2], a[3])
            return H["logical_scalar"](
                s < target_s or t < target_t)
        raise EvalError(
            "balloon: عمل یکی از 'hash' و 'derive' و 'verify' "
            "و 'needsrehash' است")

    return {"balloon": (
        balloon,
        "h = balloon('hash', pw, s, t) / ok = balloon('verify', "
        "pw, h) / ok = balloon('needsrehash', h, s, t) / raw = "
        "balloon('derive', pw, saltHex, s, t)\n"
        "درهم‌سازی گذرواژهٔ حافظه‌سخت بالون با نمک و کشش کلید: "
        "بافر s بلوکی از زنجیرهٔ درهم گذرواژه و نمک پر می‌شود و "
        "t دور آمیزش هر بلوک را با سه بلوک شبه‌تصادفی دیگر "
        "درهم می‌کند، پس مهاجم کم‌حافظه هزینهٔ بازمحاسبهٔ سنگین "
        "می‌پردازد؛ همان ویژگی که PBKDF2 ندارد. خروجی رشتهٔ "
        "PHC با پارامترها و نمک است و needsrehash ارتقای "
        "پارامتر هنگام ورود را نشان می‌دهد. نمک صریح فقط برای "
        "تست است.\n"
        "مثال: h = balloon('hash', 'correct horse', 1024, 3); "
        "ok = balloon('verify', 'correct horse', h);",
        (-1, 1), "رمزنگاری و امنیت داده")}
