"""Phase 205: zip/unzip/tar/untar with path-traversal protection."""
import os
import tarfile
import zipfile


def register(H):
    EvalError = H["EvalError"]
    CellArray = H["CellArray"]

    def _text(v, what, fname):
        t = H["text_of"](v)
        if t is None or not t.strip():
            raise EvalError(f"{fname}: {what} رشتهٔ ناتهی است")
        return t

    def _file_list(v, fname):
        t = H["text_of"](v)
        if t is not None:
            names = [t]
        elif isinstance(v, CellArray):
            names = []
            for item in v.flat_column_major():
                names.append(_text(item, "نام فایل در سلول", fname))
        else:
            raise EvalError(
                f"{fname}: فهرست فایل‌ها رشته یا سلول‌آرایهٔ رشته‌هاست")
        if not names:
            raise EvalError(f"{fname}: دست‌کم یک فایل لازم است")
        for name in names:
            if not os.path.exists(name):
                raise EvalError(f"{fname}: فایل '{name}' وجود ندارد")
        return names

    def _collect(names, fname):
        """(disk path, archive name) pairs; directories walk recursively."""
        pairs = []
        for name in names:
            if os.path.isdir(name):
                base = os.path.dirname(os.path.abspath(name))
                for root, dirs, files in os.walk(name):
                    dirs.sort()
                    for f in sorted(files):
                        disk = os.path.join(root, f)
                        pairs.append((disk, os.path.relpath(
                            os.path.abspath(disk), base)))
            else:
                pairs.append((name, os.path.basename(name)))
        if not pairs:
            raise EvalError(f"{fname}: هیچ فایلی برای بایگانی نیست")
        seen = set()
        for _disk, arc in pairs:
            if arc in seen:
                raise EvalError(
                    f"{fname}: نام '{arc}' در بایگانی تکراری می‌شود")
            seen.add(arc)
        return pairs

    def _safe_target(folder, arcname, fname):
        if os.path.isabs(arcname):
            raise EvalError(
                f"{fname}: مسیر مطلق در بایگانی پذیرفته نیست: {arcname}")
        dest = os.path.normpath(os.path.join(folder, arcname))
        root = os.path.abspath(folder)
        if os.path.abspath(dest) != root and not os.path.abspath(
                dest).startswith(root + os.sep):
            raise EvalError(
                f"{fname}: مسیر بیرون از پوشهٔ مقصد در بایگانی: {arcname}")
        return dest

    def _cell(names):
        return CellArray([[n] for n in names]) if names else CellArray([[]])

    def zip_fn(it, a):
        if len(a) != 2:
            raise EvalError(
                "zip دو ورودی می‌خواهد: names = zip(zipfilename, filenames)")
        target = _text(a[0], "نام فایل zip", "zip")
        if not target.lower().endswith(".zip"):
            target += ".zip"
        pairs = _collect(_file_list(a[1], "zip"), "zip")
        try:
            with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
                for disk, arc in pairs:
                    zf.write(disk, arc)
        except OSError as exc:
            raise EvalError(
                f"zip: بایگانی '{target}' ساخته نشد "
                f"({exc.strerror or exc})") from None
        return _cell([arc for _d, arc in pairs])

    def unzip_fn(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "unzip یک یا دو ورودی می‌خواهد: "
                "names = unzip(zipfilename, outputfolder)")
        source = _text(a[0], "نام فایل zip", "unzip")
        if not os.path.isfile(source):
            if os.path.isfile(source + ".zip"):
                source += ".zip"
            else:
                raise EvalError(f"unzip: فایل '{source}' وجود ندارد")
        folder = _text(a[1], "پوشهٔ مقصد", "unzip") if len(a) == 2 else "."
        try:
            with zipfile.ZipFile(source) as zf:
                members = [i for i in zf.infolist() if not i.is_dir()]
                dests = [_safe_target(folder, i.filename, "unzip")
                         for i in members]
                os.makedirs(folder, exist_ok=True)
                for info, dest in zip(members, dests):
                    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
                    with zf.open(info) as src, open(dest, "wb") as out:
                        while True:
                            chunk = src.read(65536)
                            if not chunk:
                                break
                            out.write(chunk)
        except zipfile.BadZipFile:
            raise EvalError(f"unzip: '{source}' فایل zip معتبر نیست") \
                from None
        except OSError as exc:
            raise EvalError(
                f"unzip: استخراج ناتمام ماند ({exc.strerror or exc})"
            ) from None
        return _cell([i.filename for i in members])

    def tar_fn(it, a):
        if len(a) != 2:
            raise EvalError(
                "tar دو ورودی می‌خواهد: names = tar(tarfilename, filenames)")
        target = _text(a[0], "نام فایل tar", "tar")
        lower = target.lower()
        if lower.endswith((".tar.gz", ".tgz")):
            mode = "w:gz"
        elif lower.endswith(".tar"):
            mode = "w"
        else:
            target += ".tar"
            mode = "w"
        pairs = _collect(_file_list(a[1], "tar"), "tar")
        try:
            with tarfile.open(target, mode) as tf:
                for disk, arc in pairs:
                    tf.add(disk, arcname=arc, recursive=False)
        except OSError as exc:
            raise EvalError(
                f"tar: بایگانی '{target}' ساخته نشد "
                f"({exc.strerror or exc})") from None
        return _cell([arc for _d, arc in pairs])

    def untar_fn(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "untar یک یا دو ورودی می‌خواهد: "
                "names = untar(tarfilename, outputfolder)")
        source = _text(a[0], "نام فایل tar", "untar")
        if not os.path.isfile(source):
            for ext in (".tar", ".tar.gz", ".tgz"):
                if os.path.isfile(source + ext):
                    source += ext
                    break
            else:
                raise EvalError(f"untar: فایل '{source}' وجود ندارد")
        folder = _text(a[1], "پوشهٔ مقصد", "untar") if len(a) == 2 else "."
        names = []
        try:
            with tarfile.open(source, "r:*") as tf:
                members = tf.getmembers()
                for member in members:
                    if member.issym() or member.islnk():
                        raise EvalError(
                            "untar: پیوند نمادین/سخت در بایگانی "
                            f"پذیرفته نیست: {member.name}")
                    if not (member.isfile() or member.isdir()):
                        raise EvalError(
                            f"untar: عضو نامتعارف در بایگانی: {member.name}")
                files = [m for m in members if m.isfile()]
                dests = [_safe_target(folder, m.name, "untar")
                         for m in files]
                os.makedirs(folder, exist_ok=True)
                for member, dest in zip(files, dests):
                    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
                    src = tf.extractfile(member)
                    if src is None:
                        raise EvalError(
                            f"untar: عضو '{member.name}' خوانده نشد")
                    with src, open(dest, "wb") as out:
                        while True:
                            chunk = src.read(65536)
                            if not chunk:
                                break
                            out.write(chunk)
                    names.append(member.name)
        except tarfile.TarError:
            raise EvalError(f"untar: '{source}' فایل tar معتبر نیست") \
                from None
        except OSError as exc:
            raise EvalError(
                f"untar: استخراج ناتمام ماند ({exc.strerror or exc})"
            ) from None
        return _cell(names)

    cat = "فایل و زمان"
    demo = ("fid = fopen(fullfile(tempdir, 'taraz_demo.txt'), 'w'); "
            "fprintf(fid, 'taraz'); fclose(fid); ")
    return {
        "zip": (zip_fn,
                "names = zip(zipfilename, filenames)\n"
                "ساختن بایگانی zip از یک فایل یا سلول‌آرایهٔ فایل‌ها و پوشه‌ها "
                "(پوشه بازگشتی افزوده می‌شود)؛ پسوند .zip در نبودش افزوده می‌شود "
                "و نام‌های درون بایگانی برگردانده می‌شوند.\n"
                "مثال: " + demo +
                "names = zip(fullfile(tempdir, 'taraz_demo.zip'), "
                "fullfile(tempdir, 'taraz_demo.txt'));",
                (2, 1), cat),
        "unzip": (unzip_fn,
                  "names = unzip(zipfilename, outputfolder)\n"
                  "استخراج بایگانی zip در پوشهٔ مقصد (پیش‌فرض پوشهٔ جاری)؛ "
                  "مسیرهای بیرون‌رونده از مقصد رد می‌شوند و نام فایل‌های "
                  "استخراج‌شده برگردانده می‌شود.\n"
                  "مثال: " + demo +
                  "zip(fullfile(tempdir, 'taraz_demo.zip'), "
                  "fullfile(tempdir, 'taraz_demo.txt')); "
                  "names = unzip(fullfile(tempdir, 'taraz_demo.zip'), tempdir);",
                  (-1, 1), cat),
        "tar": (tar_fn,
                "names = tar(tarfilename, filenames)\n"
                "ساختن بایگانی tar از فایل‌ها و پوشه‌ها؛ پسوند .tar.gz یا .tgz "
                "فشرده‌سازی gzip را روشن می‌کند و نام‌های درون بایگانی "
                "برگردانده می‌شوند.\n"
                "مثال: " + demo +
                "names = tar(fullfile(tempdir, 'taraz_demo.tar'), "
                "fullfile(tempdir, 'taraz_demo.txt'));",
                (2, 1), cat),
        "untar": (untar_fn,
                  "names = untar(tarfilename, outputfolder)\n"
                  "استخراج بایگانی tar (و tar.gz) در پوشهٔ مقصد؛ پیوندهای "
                  "نمادین و مسیرهای بیرون‌رونده از مقصد رد می‌شوند و نام "
                  "فایل‌های استخراج‌شده برگردانده می‌شود.\n"
                  "مثال: " + demo +
                  "tar(fullfile(tempdir, 'taraz_demo.tar'), "
                  "fullfile(tempdir, 'taraz_demo.txt')); "
                  "names = untar(fullfile(tempdir, 'taraz_demo.tar'), tempdir);",
                  (-1, 1), cat),
    }
