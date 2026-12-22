"""Phase 263: Base64 encode/decode (base64encode, base64decode).

RFC 4648.  Text is encoded as UTF-8 bytes; a numeric byte vector
(values 0..255) may also be encoded.  Decoding is strict: characters
outside the alphabet, bad padding and non-UTF-8 payloads are errors,
never silently dropped.  An optional second input true selects the
URL-safe alphabet (- and _ instead of + and /).
"""
import base64
import binascii


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def urlsafe(name, a):
        if len(a) == 1:
            return False
        if len(a) != 2:
            raise EvalError(f"{name} یک یا دو ورودی می‌خواهد")
        t = H["text_of"](a[1])
        if t is not None:
            if t.strip().lower() in ("urlsafe", "url"):
                return True
            raise EvalError(f"{name}: گزینهٔ متنی فقط 'urlsafe' است")
        try:
            return bool(H["scalar"](a[1]))
        except EvalError:
            raise EvalError(f"{name}: ورودی دوم باید منطقی یا "
                            "'urlsafe' باشد") from None

    def encode(it, a):
        if len(a) not in (1, 2):
            raise EvalError("base64encode یک ورودی می‌خواهد: "
                            "s = base64encode(text)")
        safe = urlsafe("base64encode", a)
        t = H["text_of"](a[0])
        if t is not None:
            raw = t.encode("utf-8")
        else:
            try:
                arr = H["as_array"](a[0])
            except EvalError:
                arr = None
            if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                    or min(arr.shape) != 1:
                raise EvalError("base64encode: ورودی باید رشتهٔ متنی یا "
                                "بردار بایت (عددهای 0 تا 255) باشد")
            vals = arr.astype(float).ravel()
            if not np.all(np.isfinite(vals)) \
                    or np.any(vals != np.floor(vals)) \
                    or np.any(vals < 0) or np.any(vals > 255):
                raise EvalError("base64encode: بایت‌ها عددهای صحیح میان "
                                "0 و 255 هستند")
            raw = bytes(int(v) for v in vals)
        fn = base64.urlsafe_b64encode if safe else base64.b64encode
        return fn(raw).decode("ascii")

    def decode(it, a):
        if len(a) not in (1, 2):
            raise EvalError("base64decode یک ورودی می‌خواهد: "
                            "s = base64decode(text)")
        safe = urlsafe("base64decode", a)
        t = H["text_of"](a[0])
        if t is None:
            raise EvalError("base64decode: ورودی باید رشتهٔ متنی باشد")
        compact = "".join(t.split())
        if safe:
            compact = compact.translate(str.maketrans("-_", "+/"))
        if len(compact) % 4 == 1:
            raise EvalError("base64decode: طول رشتهٔ base64 نامعتبر است")
        compact += "=" * (-len(compact) % 4)
        try:
            raw = base64.b64decode(compact, validate=True)
        except (binascii.Error, ValueError):
            raise EvalError("base64decode: رشتهٔ base64 نامعتبر است؛ "
                            "فقط حرف، عدد، +، / و = پایانی مجاز است") \
                from None
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            raise EvalError("base64decode: دادهٔ رمزگشایی‌شده متن "
                            "UTF-8 معتبر نیست") from None

    return {
        "base64encode": (
            encode,
            "s = base64encode(text)  یا  base64encode(bytes, true)\n"
            "رمزگذاری base64 (RFC 4648) متن با بایت‌های UTF-8 یا بردار "
            "بایت عددی 0 تا 255. ورودی دوم true الفبای امن برای URL "
            "(- و _) را برمی‌گزیند.\n"
            "مثال: s = base64encode('hello')",
            (-1, 1), "متن و رشته"),
        "base64decode": (
            decode,
            "s = base64decode(text)  یا  base64decode(text, true)\n"
            "رمزگشایی سخت‌گیرانهٔ base64 به متن UTF-8؛ نویسهٔ بیرون از "
            "الفبا، padding نادرست یا دادهٔ غیر UTF-8 خطاست. فاصله‌های "
            "سفید نادیده گرفته می‌شوند و ورودی دوم true الفبای URL-safe "
            "را می‌پذیرد.\n"
            "مثال: s = base64decode('aGVsbG8=')",
            (-1, 1), "متن و رشته"),
    }
