"""Phase 658: JSON Web Tokens (jwt), HS256 only.

Signs a JSON payload exactly as given (byte-for-byte, so key order
and spacing are the caller's) with header {"alg":"HS256","typ":"JWT"}
and HMAC-SHA256; verification recomputes the signature in constant
time, pins the algorithm to HS256 (rejecting 'none' and algorithm
confusion), and enforces exp/nbf claims against a supplied or
current time with optional leeway.  'decode' inspects a token
without trusting it.  Payload and header come back as JSON text.
"""
import base64
import hashlib
import hmac as _hmac
import json
import time as _time


def _b64url(raw):
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _unb64url(text):
    if any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                    "abcdefghijklmnopqrstuvwxyz0123456789-_"
           for c in text):
        raise ValueError
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def text(v, what):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"jwt: {what} باید رشته باشد")
        return t

    def parse_token(token):
        parts = token.strip().split(".")
        if len(parts) != 3 or not all(parts):
            raise EvalError("jwt: توکن سه بخش جداشده با نقطه است")
        try:
            header_raw = _unb64url(parts[0])
            payload_raw = _unb64url(parts[1])
            signature = _unb64url(parts[2])
            header = json.loads(header_raw.decode("utf-8"))
            payload = json.loads(payload_raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise EvalError("jwt: توکن base64url یا JSON معتبر "
                            "نیست") from None
        if not isinstance(header, dict) or not isinstance(payload,
                                                           dict):
            raise EvalError("jwt: سربرگ و بار توکن شیء JSON هستند")
        return parts, header, payload, header_raw, payload_raw, \
            signature

    def jwt(it, a):
        if not a:
            raise EvalError("jwt عمل می‌خواهد: token = jwt('sign', "
                            "'{\"sub\":\"1\"}', secret)")
        action = text(a[0], "عمل").strip().lower()
        if action == "sign":
            if len(a) != 3:
                raise EvalError("jwt: sign بار JSON و راز می‌خواهد: "
                                "token = jwt('sign', payloadJson, "
                                "secret)")
            payload_text = text(a[1], "بار JSON")
            secret = text(a[2], "راز").encode("utf-8")
            if not secret:
                raise EvalError("jwt: راز تهی نیست")
            try:
                payload = json.loads(payload_text)
            except ValueError:
                raise EvalError("jwt: بار، JSON معتبر نیست") from None
            if not isinstance(payload, dict):
                raise EvalError("jwt: بار شیء JSON است")
            header_b64 = _b64url(b'{"alg":"HS256","typ":"JWT"}')
            payload_b64 = _b64url(payload_text.encode("utf-8"))
            signing = f"{header_b64}.{payload_b64}".encode("ascii")
            sig = _hmac.new(secret, signing, hashlib.sha256).digest()
            return f"{header_b64}.{payload_b64}.{_b64url(sig)}"
        if action == "verify":
            # verify(token, secret) | verify(token, secret, now)
            # | verify(token, secret, now, leeway)
            if len(a) not in (3, 4, 5):
                raise EvalError("jwt: verify توکن و راز و زمان "
                                "اختیاری می‌خواهد: info = jwt("
                                "'verify', token, secret, now)")
            token = text(a[1], "توکن")
            secret = text(a[2], "راز").encode("utf-8")
            now = _time.time()
            leeway = 0.0
            if len(a) >= 4:
                try:
                    now = float(H["scalar"](a[3]))
                except EvalError:
                    raise EvalError("jwt: زمان کنونی عدد یونیکس "
                                    "است") from None
            if len(a) == 5:
                try:
                    leeway = float(H["scalar"](a[4]))
                except EvalError:
                    raise EvalError("jwt: مهلت ارفاق عدد ثانیه "
                                    "است") from None
                if leeway < 0:
                    raise EvalError("jwt: مهلت ارفاق نامنفی است")
            parts, header, payload, header_raw, payload_raw, \
                signature = parse_token(token)
            reason = ""
            if header.get("alg") != "HS256":
                reason = "alg-not-hs256"
            else:
                signing = f"{parts[0]}.{parts[1]}".encode("ascii")
                expected = _hmac.new(secret, signing,
                                     hashlib.sha256).digest()
                if not _hmac.compare_digest(expected, signature):
                    reason = "bad-signature"
                elif "exp" in payload:
                    exp = payload["exp"]
                    if not isinstance(exp, (int, float)) or \
                            isinstance(exp, bool):
                        reason = "bad-exp"
                    elif now > exp + leeway:
                        reason = "expired"
                if not reason and "nbf" in payload:
                    nbf = payload["nbf"]
                    if not isinstance(nbf, (int, float)) or \
                            isinstance(nbf, bool):
                        reason = "bad-nbf"
                    elif now + leeway < nbf:
                        reason = "not-yet-valid"
            fields = ["valid", "reason", "header", "payload"]
            row = {"valid": H["logical_scalar"](not reason),
                   "reason": reason,
                   "header": header_raw.decode("utf-8"),
                   "payload": payload_raw.decode("utf-8")}
            return StructArray(fields, [[row]])
        if action == "decode":
            if len(a) != 2:
                raise EvalError("jwt: decode توکن می‌خواهد: info = "
                                "jwt('decode', token)")
            _parts, _header, _payload, header_raw, payload_raw, \
                _sig = parse_token(text(a[1], "توکن"))
            fields = ["header", "payload"]
            row = {"header": header_raw.decode("utf-8"),
                   "payload": payload_raw.decode("utf-8")}
            return StructArray(fields, [[row]])
        raise EvalError("jwt: عمل یکی از 'sign' و 'verify' و "
                        "'decode' است")

    return {"jwt": (
        jwt,
        "token = jwt('sign', payloadJson, secret) / info = jwt("
        "'verify', token, secret, now)\n"
        "توکن وب JSON فقط با HS256: بار JSON دقیقاً همان‌طور که داده "
        "شده امضا می‌شود؛ وارسی امضا را زمان‌ثابت می‌سنجد، الگوریتم "
        "را به HS256 میخ می‌کند (رد 'none' و سردرگمی الگوریتم) و "
        "ادعاهای exp و nbf را با زمان داده‌شده یا اکنون و مهلت ارفاق "
        "اختیاری وارسی می‌کند؛ دلیل رد در info.reason است. عمل "
        "'decode' بی‌اعتماد به توکن سربرگ و بار را نشان می‌دهد.\n"
        "مثال: token = jwt('sign', "
        "'{\"sub\":\"1234567890\",\"name\":\"John Doe\","
        "\"iat\":1516239022}', 'your-256-bit-secret'); "
        "info = jwt('verify', token, 'your-256-bit-secret', "
        "1516239022);",
        (-1, 1), "رمزنگاری و امنیت داده")}
