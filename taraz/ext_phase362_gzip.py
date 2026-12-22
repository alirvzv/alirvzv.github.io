"""Phase 362: gzip/gunzip single-file compression (zip/tar exist, 205).

gzip(file) writes file.gz beside it (or to an explicit output path)
and returns the output path; gunzip reverses it, stripping .gz.
"""
import gzip as _gzip
import os
import shutil


def register(H):
    EvalError = H["EvalError"]

    def path_of(a, name, what):
        t = H["text_of"](a)
        if t is None or not t.strip():
            raise EvalError(f"{name}: {what} باید مسیر رشته‌ای باشد")
        return t

    def gzip_fn(it, a):
        if len(a) not in (1, 2):
            raise EvalError("gzip یک یا دو ورودی می‌خواهد: "
                            "out = gzip(file, outFile)")
        src = path_of(a[0], "gzip", "فایل ورودی")
        if not os.path.isfile(src):
            raise EvalError(f"gzip: فایل یافت نشد: {src}")
        dst = path_of(a[1], "gzip", "فایل خروجی") if len(a) == 2 \
            else src + ".gz"
        if os.path.abspath(dst) == os.path.abspath(src):
            raise EvalError("gzip: خروجی نباید همان فایل ورودی باشد")
        try:
            with open(src, "rb") as f_in, \
                    _gzip.open(dst, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
        except OSError as e:
            raise EvalError(f"gzip: خطای نوشتن: {e.strerror or e}") \
                from None
        return dst

    def gunzip_fn(it, a):
        if len(a) not in (1, 2):
            raise EvalError("gunzip یک یا دو ورودی می‌خواهد: "
                            "out = gunzip(file.gz, outFile)")
        src = path_of(a[0], "gunzip", "فایل ورودی")
        if not os.path.isfile(src):
            raise EvalError(f"gunzip: فایل یافت نشد: {src}")
        if len(a) == 2:
            dst = path_of(a[1], "gunzip", "فایل خروجی")
        elif src.endswith(".gz"):
            dst = src[:-3]
        else:
            raise EvalError("gunzip: نام فایل باید به .gz ختم شود یا "
                            "مسیر خروجی داده شود")
        if os.path.abspath(dst) == os.path.abspath(src):
            raise EvalError("gunzip: خروجی نباید همان فایل ورودی باشد")
        try:
            with _gzip.open(src, "rb") as f_in, open(dst, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
        except (OSError, EOFError) as e:
            raise EvalError("gunzip: فایل gzip معتبر نیست: "
                            f"{getattr(e, 'strerror', None) or e}") from None
        return dst

    cat = "فایل و زمان"
    return {
        "gzip": (gzip_fn,
                 "out = gzip(file, outFile)\n"
                 "فشرده‌سازی یک فایل با gzip؛ بی‌ outFile خروجی file.gz "
                 "کنار همان فایل است و مسیر خروجی برگردانده می‌شود.\n"
                 "مثال: fid = fopen(fullfile(tempdir, 'taraz_gz.txt'), 'w'); fwrite(fid, 'taraz'); fclose(fid); out = gzip(fullfile(tempdir, 'taraz_gz.txt'));",
                 (-1, 1), cat),
        "gunzip": (gunzip_fn,
                   "out = gunzip(file.gz, outFile)\n"
                   "بازکردن فایل gzip؛ بی‌ outFile پسوند .gz برداشته "
                   "می‌شود و مسیر خروجی برگردانده می‌شود.\n"
                   "مثال: fid = fopen(fullfile(tempdir, 'taraz_gz.txt'), 'w'); fwrite(fid, 'taraz'); fclose(fid); gz = gzip(fullfile(tempdir, 'taraz_gz.txt')); out = gunzip(gz);",
                   (-1, 1), cat),
    }
