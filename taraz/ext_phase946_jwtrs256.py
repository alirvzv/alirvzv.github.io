"""Phase 946: signed JWT with RS256 (jwtrs256).

The existing jwt builtin is HS256-only (shared secret).  This is the
asymmetric counterpart: RSASSA-PKCS1-v1_5 with SHA-256 (RFC 7518
RS256), so verifiers need only the public key.  'keygen' makes an
RSA key pair (hex strings; an optional seed makes it reproducible
for tests only), 'sign' signs a JSON payload exactly as given with
an optional kid header, 'verify' pins alg to RS256 (rejecting
'none' and HS256 confusion), checks the signature in the PKCS#1
v1.5 encoding, and enforces exp/nbf plus optional aud/iss claims,
returning a struct with valid/reason/claims instead of raising for
an untrusted token.  'decode' inspects without trusting.
"""
import base64
import hashlib
import json
import math
import random
import secrets
import time as _time

_DIGEST_INFO = bytes.fromhex(
    "3031300d060960864801650304020105000420")


def _b64url(raw):
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _unb64url(text):
    if any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                    "abcdefghijklmnopqrstuvwxyz0123456789-_"
           for c in text):
        raise ValueError
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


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


def _emsa_encode(msg, k):
    digest = hashlib.sha256(msg).digest()
    t = _DIGEST_INFO + digest
    if k < len(t) + 11:
        raise ValueError
    return b"\x00\x01" + b"\xff" * (k - len(t) - 3) + b"\x00" + t


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def text(v, what):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"jwtrs256: {what} باید رشته باشد")
        return t

    def hexint(v, what):
        t = text(v, what).strip().lower()
        if t.startswith("0x"):
            t = t[2:]
        if not t or any(c not in "0123456789abcdef" for c in t):
            raise EvalError(
                f"jwtrs256: {what} عدد صحیح هگزادسیمال است")
        return int(t, 16)

    def scalar_num(v, what):
        try:
            return float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"jwtrs256: {what} عدد اسکالر است") \
                from None

    def keygen(a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "jwtrs256: keygen بیت‌ها و بذر اختیاری می‌خواهد: "
                "key = jwtrs256('keygen', 2048)")
        bits = scalar_num(a[0], "bits")
        if bits != int(bits) or int(bits) % 2 or \
                not 512 <= bits <= 4096:
            raise EvalError(
                "jwtrs256: bits عدد زوج میان 512 و 4096 است")
        bits = int(bits)
        if len(a) == 2:
            seed = scalar_num(a[1], "seed")
            rng = random.Random(int(seed))
        else:
            rng = random.Random(secrets.randbits(256))
        e = 65537
        while True:
            p = _gen_prime(bits // 2, rng)
            q = _gen_prime(bits // 2, rng)
            if p == q:
                continue
            n = p * q
            if n.bit_length() != bits:
                continue
            lam = math.lcm(p - 1, q - 1)
            if math.gcd(e, lam) != 1:
                continue
            d = pow(e, -1, lam)
            break
        fields = ["n", "e", "d", "bits"]
        row = {"n": format(n, "x"), "e": format(e, "x"),
               "d": format(d, "x"), "bits": num(bits)}
        return StructArray(fields, [[row]])

    def sign(a):
        if not 4 <= len(a) <= 5:
            raise EvalError(
                "jwtrs256: sign محمولهٔ JSON و n و d هگزادسیمال "
                "می‌خواهد: tok = jwtrs256('sign', payload, key.n, "
                "key.d, 'kid-1')")
        payload = text(a[1], "payload")
        try:
            json.loads(payload)
        except ValueError:
            raise EvalError(
                "jwtrs256: payload باید JSON معتبر باشد") from None
        n = hexint(a[2], "n")
        d = hexint(a[3], "d")
        header = {"alg": "RS256", "typ": "JWT"}
        if len(a) == 5:
            header["kid"] = text(a[4], "kid")
        signing = (_b64url(json.dumps(
            header, separators=(",", ":")).encode())
            + "." + _b64url(payload.encode("utf-8")))
        k = (n.bit_length() + 7) // 8
        try:
            em = _emsa_encode(signing.encode("ascii"), k)
        except ValueError:
            raise EvalError(
                "jwtrs256: کلید برای RS256 کوچک است") from None
        sig = pow(int.from_bytes(em, "big"), d, n)
        return signing + "." + _b64url(sig.to_bytes(k, "big"))

    def split_token(tok):
        parts = tok.strip().split(".")
        if len(parts) != 3:
            raise ValueError
        header = json.loads(_unb64url(parts[0]))
        payload_raw = _unb64url(parts[1])
        claims = json.loads(payload_raw)
        sig = _unb64url(parts[2]) if parts[2] else b""
        if not isinstance(header, dict) or \
                not isinstance(claims, dict):
            raise ValueError
        return parts, header, payload_raw, claims, sig

    def verify(a):
        if not 4 <= len(a) <= 7:
            raise EvalError(
                "jwtrs256: verify توکن و n و e می‌خواهد و now و "
                "aud و iss اختیاری‌اند: info = jwtrs256('verify', "
                "tok, key.n, key.e)")
        tok = text(a[1], "token")
        n = hexint(a[2], "n")
        e = hexint(a[3], "e")
        now = _time.time()
        aud = iss = None
        if len(a) >= 5:
            now = scalar_num(a[4], "now")
        if len(a) >= 6:
            aud = text(a[5], "aud")
        if len(a) >= 7:
            iss = text(a[6], "iss")

        def result(valid, reason, claims_text=""):
            fields = ["valid", "reason", "claims"]
            row = {"valid": num(1 if valid else 0),
                   "reason": reason, "claims": claims_text}
            return StructArray(fields, [[row]])

        try:
            parts, header, payload_raw, claims, sig = \
                split_token(tok)
        except (ValueError, UnicodeDecodeError):
            return result(False, "malformed")
        claims_text = payload_raw.decode("utf-8", "replace")
        if header.get("alg") != "RS256":
            return result(False, "alg", claims_text)
        k = (n.bit_length() + 7) // 8
        if len(sig) != k:
            return result(False, "signature", claims_text)
        em = pow(int.from_bytes(sig, "big"), e, n).to_bytes(k, "big")
        try:
            expected = _emsa_encode(
                (parts[0] + "." + parts[1]).encode("ascii"), k)
        except ValueError:
            return result(False, "key-too-small", claims_text)
        import hmac as _hmac
        if not _hmac.compare_digest(em, expected):
            return result(False, "signature", claims_text)
        for claim in ("exp", "nbf", "iat"):
            if claim in claims and not isinstance(
                    claims[claim], (int, float)):
                return result(False, claim, claims_text)
        if "exp" in claims and now >= claims["exp"]:
            return result(False, "expired", claims_text)
        if "nbf" in claims and now < claims["nbf"]:
            return result(False, "not-yet-valid", claims_text)
        if aud is not None:
            claim_aud = claims.get("aud")
            auds = claim_aud if isinstance(claim_aud, list) \
                else [claim_aud]
            if aud not in auds:
                return result(False, "aud", claims_text)
        if iss is not None and claims.get("iss") != iss:
            return result(False, "iss", claims_text)
        return result(True, "ok", claims_text)

    def decode(a):
        if len(a) != 2:
            raise EvalError(
                "jwtrs256: decode توکن می‌خواهد: info = "
                "jwtrs256('decode', tok)")
        tok = text(a[1], "token")
        try:
            parts, header, payload_raw, claims, sig = \
                split_token(tok)
        except (ValueError, UnicodeDecodeError):
            raise EvalError(
                "jwtrs256: توکن سه‌بخشی base64url با JSON معتبر "
                "نیست") from None
        fields = ["header", "claims", "kid"]
        row = {"header": json.dumps(header),
               "claims": payload_raw.decode("utf-8", "replace"),
               "kid": str(header.get("kid", ""))}
        return StructArray(fields, [[row]])

    def jwtrs256(it, a):
        if not a:
            raise EvalError(
                "jwtrs256 عمل می‌خواهد: key = jwtrs256('keygen', "
                "2048)")
        action = text(a[0], "عمل").strip().lower()
        if action == "keygen":
            return keygen(a[1:])
        if action == "sign":
            return sign(a)
        if action == "verify":
            return verify(a)
        if action == "decode":
            return decode(a)
        raise EvalError(
            "jwtrs256: عمل یکی از 'keygen' و 'sign' و 'verify' و "
            "'decode' است")

    return {"jwtrs256": (
        jwtrs256,
        "key = jwtrs256('keygen', 2048) / tok = jwtrs256('sign', "
        "payloadJson, key.n, key.d, kid) / info = jwtrs256('verify', "
        "tok, key.n, key.e, now, aud, iss)\n"
        "توکن JWT امضاشده با RS256 (RSASSA-PKCS1-v1_5 با SHA-256)؛ "
        "برخلاف jwt که HS256 و راز مشترک است، این‌جا راستی‌آزما "
        "فقط کلید عمومی می‌خواهد. verify الگوریتم را روی RS256 "
        "قفل می‌کند (none و HS256 رد می‌شوند)، exp و nbf و در صورت "
        "دادن aud و iss را وارسی می‌کند و به جای خطا ساختار "
        "valid و reason و claims برمی‌گرداند. بذر keygen فقط برای "
        "تست است.\n"
        "مثال: key = jwtrs256('keygen', 512, 42); "
        "tok = jwtrs256('sign', '{\"sub\":\"u1\",\"exp\":9999999999}', "
        "key.n, key.d, 'kid-1'); "
        "info = jwtrs256('verify', tok, key.n, key.e, 1000);",
        (-1, 1), "رمزنگاری و امنیت داده")}
