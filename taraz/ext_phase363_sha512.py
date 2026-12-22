"""Phase 363: SHA-512, HMAC and PBKDF2 (md5/sha256/crc32 exist, 206).

sha512(text) hex digest of UTF-8 bytes; hmac(key, msg, algo) keyed
hash (RFC 2104); pbkdf2(password, salt, iterations, keyLen, algo)
password-based key derivation (RFC 8018), hex output.
"""
import hashlib
import hmac as _hmac

_ALGOS = ("sha1", "sha224", "sha256", "sha384", "sha512")


def register(H):
    EvalError = H["EvalError"]

    def text(a, name, what):
        t = H["text_of"](a)
        if t is None:
            raise EvalError(f"{name}: {what} باید رشته باشد")
        return t

    def algo(a, name):
        t = text(a, name, "نام الگوریتم").strip().lower().replace("-", "")
        if t not in _ALGOS:
            raise EvalError(f"{name}: الگوریتم یکی از "
                            + "، ".join(_ALGOS) + " است")
        return t

    def sha512(it, a):
        if len(a) != 1:
            raise EvalError("sha512 یک ورودی می‌خواهد: h = sha512(text)")
        return hashlib.sha512(text(a[0], "sha512", "متن")
                              .encode("utf-8")).hexdigest()

    def hmac_fn(it, a):
        if len(a) not in (2, 3):
            raise EvalError("hmac دو یا سه ورودی می‌خواهد: "
                            "h = hmac(key, msg, 'sha256')")
        key = text(a[0], "hmac", "کلید").encode("utf-8")
        msg = text(a[1], "hmac", "پیام").encode("utf-8")
        name = algo(a[2], "hmac") if len(a) == 3 else "sha256"
        return _hmac.new(key, msg, name).hexdigest()

    def pbkdf2(it, a):
        if len(a) not in (2, 3, 4, 5):
            raise EvalError("pbkdf2 دو تا پنج ورودی می‌خواهد: "
                            "k = pbkdf2(password, salt, iterations, "
                            "keyLen, 'sha256')")
        pw = text(a[0], "pbkdf2", "گذرواژه").encode("utf-8")
        salt = text(a[1], "pbkdf2", "نمک (salt)").encode("utf-8")
        if not salt:
            raise EvalError("pbkdf2: نمک (salt) نباید تهی باشد")
        nums = []
        for i, what, default in ((2, "شمار تکرار", 100000),
                                 (3, "طول کلید (بایت)", 32)):
            if len(a) > i:
                try:
                    v = float(H["scalar"](a[i]))
                except EvalError:
                    raise EvalError(f"pbkdf2: {what} باید عدد صحیح "
                                    "مثبت باشد") from None
                if v != int(v) or v <= 0:
                    raise EvalError(f"pbkdf2: {what} باید عدد صحیح "
                                    "مثبت باشد")
                nums.append(int(v))
            else:
                nums.append(default)
        name = algo(a[4], "pbkdf2") if len(a) == 5 else "sha256"
        return hashlib.pbkdf2_hmac(name, pw, salt, nums[0],
                                   dklen=nums[1]).hex()

    cat = "ابزار توسعه"
    return {
        "sha512": (sha512,
                   "h = sha512(text)\n"
                   "هش SHA-512 متن (UTF-8) به صورت رشتهٔ هگز 128 نویسه‌ای.\n"
                   "مثال: h = sha512('abc')",
                   (1, 1), cat),
        "hmac": (hmac_fn,
                 "h = hmac(key, msg, algo)\n"
                 "کد احراز هویت پیام با کلید (RFC 2104)؛ algo پیش‌فرض "
                 "'sha256' و خروجی هگز است.\n"
                 "مثال: h = hmac('key', 'message', 'sha256')",
                 (-1, 1), cat),
        "pbkdf2": (pbkdf2,
                   "k = pbkdf2(password, salt, iterations, keyLen, algo)\n"
                   "اشتقاق کلید از گذرواژه (RFC 8018)؛ پیش‌فرض 100000 تکرار، "
                   "کلید 32 بایتی و 'sha256'؛ خروجی هگز است.\n"
                   "مثال: k = pbkdf2('password', 'salt', 100000, 32)",
                   (-1, 1), cat),
    }
