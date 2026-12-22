"""Phase 656: password hashing (passwordhash).

Salted, deliberately slow password hashing with PBKDF2-HMAC-SHA256
(default 600,000 iterations, the OWASP 2023 recommendation) and
scrypt (n=2^14, r=8, p=1) as the memory-hard alternative.  Encoded
output is a PHC-style string carrying algorithm, parameters, salt
and derived key in base64, so verification needs nothing else and
parameters can be raised later.  Comparison is constant-time
(hmac.compare_digest).  A raw 'derive' action exposes PBKDF2 for
known-answer testing; a fixed salt option exists for tests only.
"""
import base64
import hashlib
import hmac as _hmac
import secrets

_DEFAULT_ITER = 600000
_MAX_ITER = 5000000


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
            raise EvalError(f"passwordhash: {what} باید رشته باشد")
        return t

    def count(v, what, lo, hi):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"passwordhash: {what} باید عدد صحیح "
                            "باشد") from None
        if x != int(x) or not lo <= x <= hi:
            raise EvalError(f"passwordhash: {what} عدد صحیح میان "
                            f"{lo} و {hi} است")
        return int(x)

    def passwordhash(it, a):
        if not a:
            raise EvalError("passwordhash عمل می‌خواهد: h = "
                            "passwordhash('hash', 'my-password')")
        action = text(a[0], "عمل").strip().lower()
        if action == "hash":
            # hash(pw) | hash(pw, algo) | hash(pw, algo, cost)
            # | hash(pw, algo, cost, saltText)  [salt for tests]
            if len(a) not in (2, 3, 4, 5):
                raise EvalError("passwordhash: hash گذرواژه و "
                                "الگوریتم و هزینهٔ اختیاری می‌خواهد: "
                                "h = passwordhash('hash', pw, "
                                "'pbkdf2', 600000)")
            pw = text(a[1], "گذرواژه").encode("utf-8")
            if not pw:
                raise EvalError("passwordhash: گذرواژه تهی نیست")
            algo = "pbkdf2"
            if len(a) >= 3:
                algo = text(a[2], "الگوریتم").strip().lower()
                if algo not in ("pbkdf2", "scrypt"):
                    raise EvalError("passwordhash: الگوریتم 'pbkdf2' "
                                    "یا 'scrypt' است")
            salt = secrets.token_bytes(16)
            if len(a) == 5:
                salt = text(a[4], "نمک").encode("utf-8")
                if len(salt) < 4:
                    raise EvalError("passwordhash: نمک دست‌کم 4 بایت "
                                    "است")
            if algo == "pbkdf2":
                iters = _DEFAULT_ITER
                if len(a) >= 4:
                    iters = count(a[3], "شمار تکرار", 1, _MAX_ITER)
                dk = hashlib.pbkdf2_hmac("sha256", pw, salt, iters,
                                         dklen=32)
                return (f"$pbkdf2-sha256$i={iters}${_b64(salt)}"
                        f"${_b64(dk)}")
            logn = 14
            if len(a) >= 4:
                logn = count(a[3], "log2(n) اسکریپت", 10, 20)
            dk = hashlib.scrypt(pw, salt=salt, n=1 << logn, r=8,
                                p=1, dklen=32,
                                maxmem=256 * 1024 * 1024)
            return (f"$scrypt$ln={logn},r=8,p=1${_b64(salt)}"
                    f"${_b64(dk)}")
        if action == "verify":
            if len(a) != 3:
                raise EvalError("passwordhash: verify گذرواژه و رشتهٔ "
                                "رمزگذاری‌شده می‌خواهد: ok = "
                                "passwordhash('verify', pw, h)")
            pw = text(a[1], "گذرواژه").encode("utf-8")
            encoded = text(a[2], "رشتهٔ رمزگذاری‌شده").strip()
            try:
                parts = encoded.split("$")
                if parts[0] != "" or len(parts) != 5:
                    raise ValueError
                algo, params, salt_b64, dk_b64 = parts[1:]
                salt, expected = _unb64(salt_b64), _unb64(dk_b64)
                if algo == "pbkdf2-sha256":
                    if not params.startswith("i="):
                        raise ValueError
                    iters = int(params[2:])
                    if not 1 <= iters <= _MAX_ITER:
                        raise ValueError
                    dk = hashlib.pbkdf2_hmac(
                        "sha256", pw, salt, iters,
                        dklen=len(expected))
                elif algo == "scrypt":
                    kv = dict(p.split("=", 1)
                              for p in params.split(","))
                    logn, r, p_ = (int(kv["ln"]), int(kv["r"]),
                                   int(kv["p"]))
                    if not (10 <= logn <= 20 and 1 <= r <= 32
                            and 1 <= p_ <= 16):
                        raise ValueError
                    dk = hashlib.scrypt(
                        pw, salt=salt, n=1 << logn, r=r, p=p_,
                        dklen=len(expected),
                        maxmem=1024 * 1024 * 1024)
                else:
                    raise ValueError
            except (ValueError, KeyError, OverflowError):
                raise EvalError("passwordhash: رشتهٔ رمزگذاری‌شده "
                                "قالب شناخته‌شده‌ای ندارد") from None
            return H["logical_scalar"](
                _hmac.compare_digest(dk, expected))
        if action == "derive":
            # derive(pw, salt, iterations, dklen) -> hex (PBKDF2)
            if len(a) != 5:
                raise EvalError("passwordhash: derive گذرواژه، نمک، "
                                "تکرار و طول کلید می‌خواهد: hex = "
                                "passwordhash('derive', pw, salt, "
                                "1000, 32)")
            pw = text(a[1], "گذرواژه").encode("utf-8")
            salt = text(a[2], "نمک").encode("utf-8")
            iters = count(a[3], "شمار تکرار", 1, _MAX_ITER)
            dklen = count(a[4], "طول کلید", 1, 128)
            return hashlib.pbkdf2_hmac("sha256", pw, salt, iters,
                                       dklen=dklen).hex()
        raise EvalError("passwordhash: عمل یکی از 'hash' و 'verify' و "
                        "'derive' است")

    return {"passwordhash": (
        passwordhash,
        "h = passwordhash('hash', pw) / ok = passwordhash('verify', "
        "pw, h)\n"
        "هش گذرواژهٔ نمک‌دار و عمداً کند: PBKDF2-HMAC-SHA256 با "
        "600000 تکرار پیش‌فرض (توصیهٔ OWASP) یا scrypt حافظه‌سخت؛ "
        "خروجی رشتهٔ سبک PHC با الگوریتم و پارامتر و نمک و کلید است "
        "و وارسی زمان‌ثابت انجام می‌شود. عمل 'derive' PBKDF2 خام را "
        "به هگزادسیمال می‌دهد و نمک ثابت فقط برای آزمون است.\n"
        "مثال: h = passwordhash('hash', 'salam-secret'); "
        "ok = passwordhash('verify', 'salam-secret', h);",
        (-1, 1), "رمزنگاری و امنیت داده")}
