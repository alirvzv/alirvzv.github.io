"""Phase 979: portable zip bundle (portablezip).

Builds a deterministic portable zip: payload files under a
name-version/ root, generated run.sh (executable) and run.bat
launchers, a README-PORTABLE.txt, and MANIFEST.sha256 covering
every other entry.  Entries are stored with the 1980 zip epoch
so identical inputs are byte-identical; no installation needed
on the target, just unzip and run.
"""
import hashlib
import io
import re
import zipfile

_NAME = re.compile(
    r"^(?:[A-Za-z0-9]|[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9])$")
_VERSION = re.compile(r"^\d+(?:\.\d+)*(?:(?:a|b|rc)\d*)?$")


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]

    def num(x):
        return np.array([[float(x)]])

    def texts(value):
        text = H["text_of"](value)
        if text is not None:
            return [text]
        if isinstance(value, CellArray):
            out = []
            for item in value.flat_column_major():
                t = H["text_of"](item)
                if t is None:
                    raise EvalError("portablezip: فایل‌ها متنی‌اند")
                out.append(t)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError("portablezip: فایل‌ها فهرست متنی‌اند")

    def portablezip(it, a):
        if len(a) != 3:
            raise EvalError(
                "portablezip سه ورودی می‌خواهد: "
                "[bytes, info] = portablezip(name, version, files)")
        name = H["text_of"](a[0])
        version = H["text_of"](a[1])
        if name is None or not _NAME.match(name.strip()):
            raise EvalError("portablezip: نام بسته نامعتبر است")
        if version is None or not _VERSION.match(version.strip()):
            raise EvalError("portablezip: نسخه مانند 1.61.0 است")
        name, version = name.strip(), version.strip()
        entries = texts(a[2])
        if not entries or len(entries) > 1000:
            raise EvalError(
                "portablezip: میان یک تا هزار فایل لازم است")
        files = {}
        for entry in entries:
            if "=" not in entry:
                raise EvalError(
                    "portablezip: هر فایل به صورت path=content است")
            path, content = entry.split("=", 1)
            path = path.strip()
            if not path or path.startswith("/") or "\\" in path \
                    or ".." in path.split("/") \
                    or not re.match(
                        r"^[A-Za-z0-9_][A-Za-z0-9_./-]*$", path):
                raise EvalError(
                    f"portablezip: مسیر نامعتبر است: {path}")
            if path in files:
                raise EvalError(
                    f"portablezip: فایل تکراری: {path}")
            files[path] = content.encode("utf-8")
        root = f"{name}-{version}"
        module = re.sub(r"[-.]+", "_", name)
        launchers = {
            "run.sh": (
                "#!/bin/sh\n"
                f"# Portable {name} {version}\n"
                "set -eu\n"
                'cd "$(dirname "$0")"\n'
                f'exec "${{PYTHON:-python3}}" -m {module} "$@"\n'
            ).encode("utf-8"),
            "run.bat": (
                "@echo off\r\n"
                f"rem Portable {name} {version}\r\n"
                "cd /d %~dp0\r\n"
                f"python -m {module} %*\r\n"
            ).encode("utf-8"),
            "README-PORTABLE.txt": (
                f"{name} {version} (portable)\n"
                "No installation: unzip, then run ./run.sh "
                "(Linux/macOS) or run.bat (Windows).\n"
                "Requires Python >= 3.10 with numpy and scipy.\n"
                "Verify files against MANIFEST.sha256.\n"
            ).encode("utf-8"),
        }
        for path, data in launchers.items():
            if path in files:
                raise EvalError(
                    f"portablezip: فایل با نام راه‌انداز: {path}")
            files[path] = data
        manifest = "".join(
            f"{hashlib.sha256(files[p]).hexdigest()}  {p}\n"
            for p in sorted(files)).encode("utf-8")
        files["MANIFEST.sha256"] = manifest
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w",
                             compression=zipfile.ZIP_STORED) as zf:
            for path in sorted(files):
                info_zip = zipfile.ZipInfo(
                    f"{root}/{path}",
                    date_time=(1980, 1, 1, 0, 0, 0))
                info_zip.compress_type = zipfile.ZIP_STORED
                mode = 0o755 if path == "run.sh" else 0o644
                info_zip.external_attr = mode << 16
                zf.writestr(info_zip, files[path])
        blob = buffer.getvalue()
        fields = ["filename", "sha256", "size", "nFiles", "root"]
        row = {
            "filename": f"{root}-portable.zip",
            "sha256": hashlib.sha256(blob).hexdigest(),
            "size": num(len(blob)),
            "nFiles": num(len(files)),
            "root": root,
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [np.array([list(blob)], dtype=float), info])

    return {
        "portablezip": (
            portablezip,
            "[bytes, info] = portablezip(name, version, files)\n"
            "بستهٔ قابل‌حمل zip قطعی می‌سازد: فایل‌های "
            "path=content زیر ریشهٔ name-version به‌همراه "
            "راه‌اندازهای run.sh اجرایی و run.bat و "
            "README-PORTABLE.txt و MANIFEST.sha256 که همهٔ "
            "ورودی‌های دیگر را پوشش می‌دهد. ورودی‌ها با مبدأ "
            "زمانی ۱۹۸۰ ذخیره می‌شوند تا ورودی یکسان بایت یکسان "
            "دهد؛ در مقصد نصب لازم نیست، گشودن و اجرا بس است.\n"
            "مثال: [bytes, info] = portablezip('taraz', '1.61.0', {'taraz/__init__.py=VERSION = 1'})",
            (-1, 2), "ابزار توسعه"),
    }
