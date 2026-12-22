"""Phase 950: capability security (capsec), macaroon-style.

A capability is an unforgeable token carrying a resource
prefix, a rights bitmask (1 read, 2 write, 4 delete, 8 admin,
further bits caller-defined) and an expiry.  Minting signs
with HMAC-SHA256 under the issuer key; attenuation needs no
key -- the holder appends a caveat and chains the signature,
sig' = HMAC(sig, caveat), exactly as macaroons do -- so a
capability can only ever be narrowed by its holder: fewer
rights, earlier expiry, longer (more specific) resource
prefix.  'attenuate' refuses widening outright, and 'verify'
recomputes the chain from the issuer key and enforces
monotonic narrowing along it, so a forged or widened caveat
fails even if it is well-formed.  Token form:
base64url(payloadJson).base64url(signature), payload holding
the base grant and the caveat list.
"""
import base64
import hashlib
import hmac as _hmac
import json


def _b64url(raw):
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _unb64url(text):
    if any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                    "abcdefghijklmnopqrstuvwxyz0123456789-_"
           for c in text):
        raise ValueError
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _caveat_bytes(caveat):
    return json.dumps(caveat, separators=(",", ":"),
                      sort_keys=True).encode("utf-8")


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def text(v, what):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"capsec: {what} باید رشته باشد")
        return t

    def grant_args(a, i):
        """resource, rights, exp at positions i, i+1, i+2."""
        resource = text(a[i], "resource")
        try:
            rights = float(H["scalar"](a[i + 1]))
            exp = float(H["scalar"](a[i + 2]))
        except EvalError:
            raise EvalError(
                "capsec: rights و exp عددی‌اند") from None
        if rights != int(rights) or not 0 <= rights < 2 ** 31:
            raise EvalError(
                "capsec: rights نقاب بیتی نامنفی است")
        if exp < 0:
            raise EvalError("capsec: exp نامنفی است")
        return resource, int(rights), exp

    def parse_token(tok):
        parts = tok.strip().split(".")
        if len(parts) != 2:
            raise ValueError
        payload = json.loads(_unb64url(parts[0]))
        sig = _unb64url(parts[1])
        if not isinstance(payload, dict):
            raise ValueError
        base = payload["base"]
        caveats = payload["caveats"]
        if not isinstance(base, dict) or \
                not isinstance(caveats, list):
            raise ValueError
        grants = [base] + caveats
        for g in grants:
            if not isinstance(g, dict) or \
                    not isinstance(g.get("res"), str) or \
                    not isinstance(g.get("rights"), int) or \
                    not isinstance(g.get("exp"), (int, float)):
                raise ValueError
        return payload, sig

    def chain_sig(key, payload):
        sig = _hmac.new(key.encode("utf-8"),
                        _caveat_bytes(payload["base"]),
                        hashlib.sha256).digest()
        for caveat in payload["caveats"]:
            sig = _hmac.new(sig, _caveat_bytes(caveat),
                            hashlib.sha256).digest()
        return sig

    def effective(payload):
        """Fold grants; None if any step widens."""
        cur = payload["base"]
        for caveat in payload["caveats"]:
            if caveat["rights"] & ~cur["rights"]:
                return None
            if caveat["exp"] > cur["exp"]:
                return None
            if not caveat["res"].startswith(cur["res"]):
                return None
            cur = caveat
        return cur

    def encode(payload, sig):
        raw = json.dumps(payload, separators=(",", ":"),
                         sort_keys=True).encode("utf-8")
        return _b64url(raw) + "." + _b64url(sig)

    def capsec(it, a):
        if not a:
            raise EvalError(
                "capsec عمل می‌خواهد: tok = capsec('mint', key, "
                "'/data', 3, 9999999999)")
        action = text(a[0], "عمل").strip().lower()
        if action == "mint":
            if len(a) != 5:
                raise EvalError(
                    "capsec: mint کلید و منبع و rights و exp "
                    "می‌خواهد")
            key = text(a[1], "key")
            resource, rights, exp = grant_args(a, 2)
            payload = {"base": {"res": resource,
                                "rights": rights, "exp": exp},
                       "caveats": []}
            return encode(payload, chain_sig(key, payload))
        if action == "attenuate":
            if len(a) != 5:
                raise EvalError(
                    "capsec: attenuate توکن و منبع و rights و "
                    "exp تازه می‌خواهد (کلید لازم نیست)")
            tok = text(a[1], "token")
            resource, rights, exp = grant_args(a, 2)
            try:
                payload, sig = parse_token(tok)
            except (ValueError, KeyError, UnicodeDecodeError):
                raise EvalError(
                    "capsec: توکن بدقالب است") from None
            cur = effective(payload)
            if cur is None:
                raise EvalError(
                    "capsec: زنجیرهٔ توکن از پیش گشاد شده است")
            if rights & ~cur["rights"]:
                raise EvalError(
                    "capsec: تضعیف نمی‌تواند حق تازه بیفزاید")
            if exp > cur["exp"]:
                raise EvalError(
                    "capsec: تضعیف نمی‌تواند انقضا را دیرتر کند")
            if not resource.startswith(cur["res"]):
                raise EvalError(
                    "capsec: منبع تازه باید زیرشاخهٔ منبع کنونی "
                    "باشد")
            caveat = {"res": resource, "rights": rights,
                      "exp": exp}
            payload = {"base": payload["base"],
                       "caveats": payload["caveats"] + [caveat]}
            if len(payload["caveats"]) > 64:
                raise EvalError(
                    "capsec: شمار قیدها بیش از اندازه است")
            sig = _hmac.new(sig, _caveat_bytes(caveat),
                            hashlib.sha256).digest()
            return encode(payload, sig)
        if action == "verify":
            if len(a) != 6:
                raise EvalError(
                    "capsec: verify توکن و کلید و منبع و حق و "
                    "now می‌خواهد")
            tok = text(a[1], "token")
            key = text(a[2], "key")
            resource = text(a[3], "resource")
            try:
                right = float(H["scalar"](a[4]))
                now = float(H["scalar"](a[5]))
            except EvalError:
                raise EvalError(
                    "capsec: right و now عددی‌اند") from None
            if right != int(right) or right <= 0 or \
                    int(right) & (int(right) - 1):
                raise EvalError(
                    "capsec: right یک بیت تنها است (1 یا 2 یا "
                    "4 یا 8 ...)")
            right = int(right)

            def result(valid, reason, eff=None):
                fields = ["valid", "reason", "rights", "exp",
                          "resource"]
                row = {"valid": num(1 if valid else 0),
                       "reason": reason,
                       "rights": num(eff["rights"]) if eff
                       else num(0),
                       "exp": num(eff["exp"]) if eff else num(0),
                       "resource": eff["res"] if eff else ""}
                return StructArray(fields, [[row]])

            try:
                payload, sig = parse_token(tok)
            except (ValueError, KeyError, UnicodeDecodeError):
                return result(False, "malformed")
            if not _hmac.compare_digest(
                    chain_sig(key, payload), sig):
                return result(False, "signature")
            eff = effective(payload)
            if eff is None:
                return result(False, "widened")
            if now >= eff["exp"]:
                return result(False, "expired", eff)
            if not resource.startswith(eff["res"]):
                return result(False, "resource", eff)
            if not eff["rights"] & right:
                return result(False, "right", eff)
            return result(True, "ok", eff)
        raise EvalError(
            "capsec: عمل یکی از 'mint' و 'attenuate' و "
            "'verify' است")

    return {"capsec": (
        capsec,
        "tok = capsec('mint', key, resource, rights, exp) / "
        "tok2 = capsec('attenuate', tok, resource, rights, exp) "
        "/ info = capsec('verify', tok, key, resource, right, "
        "now)\n"
        "امنیت قابلیتی به سبک ماکارون: توکن جعل‌ناپذیر با "
        "پیشوند منبع و نقاب بیتی حقوق (1 خواندن و 2 نوشتن و 4 "
        "حذف و 8 مدیر) و انقضا. تضعیف کلید نمی‌خواهد و امضا را "
        "زنجیره‌ای می‌کند، پس دارنده فقط می‌تواند قابلیت را "
        "تنگ‌تر کند: حق کمتر و انقضای زودتر و منبع خاص‌تر؛ "
        "گشادکردن هم در attenuate رد می‌شود و هم در verify، "
        "حتی اگر قید جعلی خوش‌قالب باشد.\n"
        "مثال: tok = capsec('mint', 'issuer-key', '/data', 3, "
        "9999999999); tok2 = capsec('attenuate', tok, "
        "'/data/report', 1, 9999999999); info = "
        "capsec('verify', tok2, 'issuer-key', '/data/report', "
        "1, 1000);",
        (-1, 1), "رمزنگاری و امنیت داده")}
