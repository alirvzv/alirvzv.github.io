"""Phase 264: percent-encoding (urlencode, urldecode).

RFC 3986: unreserved characters A-Z a-z 0-9 - _ . ~ pass through,
everything else becomes %XX of its UTF-8 bytes (space is %20, not +).
Decoding accepts %XX sequences and, following the HTML form
convention, treats + as a space; malformed escapes and non-UTF-8
payloads are errors.
"""

_UNRESERVED = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_.~")
_HEX = frozenset("0123456789abcdefABCDEF")


def register(H):
    EvalError = H["EvalError"]

    def text(name, a):
        if len(a) != 1:
            raise EvalError(f"{name} یک ورودی می‌خواهد: s = {name}(text)")
        t = H["text_of"](a[0])
        if t is None:
            raise EvalError(f"{name}: ورودی باید رشتهٔ متنی باشد")
        return t

    def encode(it, a):
        t = text("urlencode", a)
        out = []
        for byte in t.encode("utf-8"):
            ch = chr(byte)
            out.append(ch if ch in _UNRESERVED else f"%{byte:02X}")
        return "".join(out)

    def decode(it, a):
        t = text("urldecode", a)
        raw = bytearray()
        i = 0
        while i < len(t):
            ch = t[i]
            if ch == "%":
                pair = t[i + 1:i + 3]
                if len(pair) != 2 or any(c not in _HEX for c in pair):
                    raise EvalError(
                        "urldecode: گریز درصدی نامعتبر در موقعیت "
                        f"{i + 1}؛ پس از % باید دو رقم شانزده‌شانزدهی "
                        "بیاید")
                raw.append(int(pair, 16))
                i += 3
            elif ch == "+":
                raw.append(0x20)
                i += 1
            else:
                raw.extend(ch.encode("utf-8"))
                i += 1
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            raise EvalError("urldecode: دادهٔ رمزگشایی‌شده متن UTF-8 "
                            "معتبر نیست") from None

    return {
        "urlencode": (
            encode,
            "s = urlencode(text)\n"
            "رمزگذاری درصدی URL (RFC 3986): نویسه‌های بی‌قید A-Z a-z 0-9 "
            "- _ . ~ می‌مانند و باقی به صورت %XX بایت‌های UTF-8 درمی‌آیند؛ "
            "فاصله %20 است.\n"
            "مثال: s = urlencode('a b&c=d')",
            (1, 1), "متن و رشته"),
        "urldecode": (
            decode,
            "s = urldecode(text)\n"
            "رمزگشایی درصدی URL به متن UTF-8؛ + فاصله خوانده می‌شود "
            "(قرارداد فرم HTML) و گریز % ناقص یا دادهٔ غیر UTF-8 خطاست.\n"
            "مثال: s = urldecode('a%20b%26c%3Dd')",
            (1, 1), "متن و رشته"),
    }
