"""Phase 657: one-time passwords (totp), RFC 4226 HOTP / RFC 6238 TOTP.

totp(secret, unixTime) returns the zero-padded code string (leading
zeros preserved, so the result is text, never a number).  The secret
is base32 (the authenticator-app form, padding optional) or raw text
with the 'text:' prefix.  Digits (6 or 8), period (default 30 s) and
hash (sha1 default, sha256, sha512) are configurable.  'hotp' takes
an explicit counter; 'verify' checks a code against a time window of
+/- w steps in constant time.  Dynamic truncation follows RFC 4226.
"""
import base64
import hashlib
import hmac as _hmac
import time as _time


def _hotp(secret, counter, digits, algo):
    msg = counter.to_bytes(8, "big")
    digest = _hmac.new(secret, msg, getattr(hashlib, algo)).digest()
    offset = digest[-1] & 0x0F
    code = int.from_bytes(digest[offset:offset + 4], "big") & 0x7FFFFFFF
    return str(code % (10 ** digits)).zfill(digits)


def register(H):
    EvalError = H["EvalError"]

    def text(v, what):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"totp: {what} باید رشته باشد")
        return t

    def secret_bytes(v):
        t = text(v, "راز").strip()
        if t.startswith("text:"):
            raw = t[5:].encode("utf-8")
            if not raw:
                raise EvalError("totp: راز تهی نیست")
            return raw
        s = t.replace(" ", "").replace("-", "").upper()
        if not s or any(c not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567="
                         for c in s):
            raise EvalError("totp: راز باید base32 باشد (یا با "
                            "پیشوند 'text:' متن خام)")
        s = s.rstrip("=")
        s += "=" * (-len(s) % 8)
        try:
            raw = base64.b32decode(s)
        except Exception:
            raise EvalError("totp: راز base32 معتبر نیست") from None
        if not raw:
            raise EvalError("totp: راز تهی نیست")
        return raw

    def number(v, what, lo, hi):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"totp: {what} باید عدد باشد") from None
        if x != int(x) or not lo <= x <= hi:
            raise EvalError(f"totp: {what} عدد صحیح میان {lo} و "
                            f"{hi} است")
        return int(x)

    def options(a, idx):
        digits, period, algo = 6, 30, "sha1"
        if len(a) > idx:
            digits = number(a[idx], "شمار رقم", 6, 8)
            if digits not in (6, 8):
                raise EvalError("totp: شمار رقم 6 یا 8 است")
        if len(a) > idx + 1:
            period = number(a[idx + 1], "دوره (ثانیه)", 1, 3600)
        if len(a) > idx + 2:
            algo = text(a[idx + 2], "الگوریتم هش").strip().lower()
            algo = algo.replace("-", "")
            if algo not in ("sha1", "sha256", "sha512"):
                raise EvalError("totp: الگوریتم یکی از 'sha1' و "
                                "'sha256' و 'sha512' است")
        if len(a) > idx + 3:
            raise EvalError("totp: ورودی اضافی داده شده است")
        return digits, period, algo

    def totp(it, a):
        if not a:
            raise EvalError("totp ورودی می‌خواهد: code = totp(secret, "
                            "unixTime)")
        if H["text_of"](a[0]) is not None and \
                text(a[0], "عمل").strip().lower() in ("hotp",
                                                       "verify"):
            action = text(a[0], "عمل").strip().lower()
            if action == "hotp":
                if len(a) < 3:
                    raise EvalError("totp: hotp راز و شمارنده "
                                    "می‌خواهد: code = totp('hotp', "
                                    "secret, counter)")
                secret = secret_bytes(a[1])
                counter = number(a[2], "شمارنده", 0, 2 ** 53)
                digits, _period, algo = options(a, 3)
                return _hotp(secret, counter, digits, algo)
            # verify(code, secret, unixTime, window, digits, period,
            #        algo)
            if len(a) < 4:
                raise EvalError("totp: verify کد، راز و زمان یونیکس "
                                "می‌خواهد: ok = totp('verify', code, "
                                "secret, unixTime)")
            code = text(a[1], "کد").strip()
            secret = secret_bytes(a[2])
            when = number(a[3], "زمان یونیکس", 0, 2 ** 53)
            window = 1
            rest = a[4:]
            if rest:
                window = number(rest[0], "پنجره", 0, 10)
                rest = rest[1:]
            digits, period, algo = options([None] + list(rest), 1) \
                if rest else (6, 30, "sha1")
            if len(code) != digits or not code.isdigit():
                return H["logical_scalar"](False)
            base = when // period
            ok = False
            for step in range(base - window, base + window + 1):
                if step < 0:
                    continue
                cand = _hotp(secret, step, digits, algo)
                if _hmac.compare_digest(cand, code):
                    ok = True
            return H["logical_scalar"](ok)
        # totp(secret, unixTime, digits, period, algo); time optional
        if len(a) > 5:
            raise EvalError("totp: حداکثر پنج ورودی: code = totp("
                            "secret, unixTime, digits, period, algo)")
        secret = secret_bytes(a[0])
        when = int(_time.time())
        if len(a) >= 2:
            when = number(a[1], "زمان یونیکس", 0, 2 ** 53)
        digits, period, algo = options(a, 2)
        return _hotp(secret, when // period, digits, algo)

    return {"totp": (
        totp,
        "code = totp(secret, unixTime) / ok = totp('verify', code, "
        "secret, unixTime, window)\n"
        "رمز یک‌بارمصرف زمانی TOTP (RFC 6238) و شمارنده‌ای HOTP "
        "(RFC 4226): راز base32 است (متن خام با پیشوند 'text:')، "
        "خروجی رشتهٔ صفرپیش‌دار 6 یا 8 رقمی با دورهٔ پیش‌فرض 30 "
        "ثانیه و هش sha1 یا sha256 یا sha512؛ زمان یونیکس اختیاری "
        "است و پیش‌فرض اکنون. وارسی با پنجرهٔ گام‌های مجاور و "
        "مقایسهٔ زمان‌ثابت انجام می‌شود.\n"
        "مثال: code = totp('JBSWY3DPEHPK3PXP', 59, 8); "
        "ok = totp('verify', code, 'JBSWY3DPEHPK3PXP', 59, 1, 8);",
        (-1, 1), "رمزنگاری و امنیت داده")}
