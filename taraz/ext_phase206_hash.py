"""Phase 206: md5/sha1/sha256/crc32 digests and file hashing."""
import hashlib
import os
import zlib


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _bytes(v, fname):
        t = H["text_of"](v)
        if t is not None:
            return t.encode("utf-8")
        a = H["as_array"](v)
        if isinstance(a, np.ndarray) and not np.iscomplexobj(a):
            a = np.asarray(a, dtype=float)
            if a.ndim == 2 and (1 in a.shape) and np.all(np.isfinite(a)) \
                    and np.all(a == np.round(a)) \
                    and np.all((a >= 0) & (a <= 255)):
                return bytes(int(x) for x in a.ravel())
        raise EvalError(
            f"{fname}: ورودی رشته یا بردار بایت (عددهای صحیح 0 تا 255) است")

    def _digest(name):
        def fn(it, a):
            if len(a) != 1:
                raise EvalError(f"{name} یک ورودی می‌خواهد: h = {name}(text)")
            data = _bytes(a[0], name)
            if name == "crc32":
                value = zlib.crc32(data) & 0xFFFFFFFF
                return H["multi_out"](it, [
                    f"{value:08x}", np.array([[float(value)]])])
            return hashlib.new(name, data).hexdigest()
        return fn

    def filehash(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "filehash یک یا دو ورودی می‌خواهد: "
                "h = filehash(filename, 'sha256')")
        path = H["text_of"](a[0])
        if path is None or not path.strip():
            raise EvalError("filehash: نام فایل رشتهٔ ناتهی است")
        algo = "sha256"
        if len(a) == 2:
            algo = H["text_of"](a[1])
            if algo is None:
                raise EvalError("filehash: نام الگوریتم رشته است")
            algo = algo.strip().lower().replace("-", "")
            if algo not in ("md5", "sha1", "sha256", "sha512", "crc32"):
                raise EvalError(
                    "filehash: الگوریتم یکی از 'md5' و 'sha1' و 'sha256' "
                    "و 'sha512' و 'crc32' است")
        if not os.path.isfile(path):
            raise EvalError(f"filehash: فایل '{path}' وجود ندارد")
        try:
            if algo == "crc32":
                value = 0
                with open(path, "rb") as fh:
                    while True:
                        chunk = fh.read(65536)
                        if not chunk:
                            break
                        value = zlib.crc32(chunk, value)
                return f"{value & 0xFFFFFFFF:08x}"
            hasher = hashlib.new(algo)
            with open(path, "rb") as fh:
                while True:
                    chunk = fh.read(65536)
                    if not chunk:
                        break
                    hasher.update(chunk)
            return hasher.hexdigest()
        except OSError as exc:
            raise EvalError(
                f"filehash: فایل '{path}' خوانده نشد "
                f"({exc.strerror or exc})") from None

    cat = "فایل و زمان"
    out = {}
    for name, label in (("md5", "MD5"), ("sha1", "SHA-1"),
                        ("sha256", "SHA-256")):
        out[name] = (_digest(name),
                     f"h = {name}(text)\n"
                     f"چکیدهٔ {label} رشته (UTF-8) یا بردار بایت، به صورت "
                     "رشتهٔ هگزادسیمال کوچک.\n"
                     f"مثال: h = {name}('abc');",
                     (1, 1), cat)
    out["crc32"] = (_digest("crc32"),
                    "[h, value] = crc32(text)\n"
                    "جمع کنترلی CRC-32 (IEEE) رشته (UTF-8) یا بردار بایت؛ "
                    "خروجی نخست هگزادسیمال هشت‌رقمی و خروجی دوم مقدار عددی است.\n"
                    "مثال: [h, value] = crc32('123456789');",
                    (1, 2), cat)
    out["filehash"] = (filehash,
                       "h = filehash(filename, 'sha256')\n"
                       "چکیدهٔ محتوای فایل به صورت جریانی (بدون بارگذاری کامل "
                       "در حافظه)؛ الگوریتم یکی از md5 و sha1 و sha256 و "
                       "sha512 و crc32 است و پیش‌فرض sha256.\n"
                       "مثال: fid = fopen(fullfile(tempdir, 'taraz_demo.txt'), 'w'); "
                       "fprintf(fid, 'abc'); fclose(fid); "
                       "h = filehash(fullfile(tempdir, 'taraz_demo.txt'), 'md5');",
                       (-1, 1), cat)
    return out
