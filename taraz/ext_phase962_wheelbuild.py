"""Phase 962: wheel package builder (wheelbuild).

Builds a real, deterministic pure-Python wheel in memory from
'path=content' entries: user files plus dist-info METADATA, WHEEL
and a RECORD whose sha256 digests (urlsafe base64, no padding)
verify against the archive contents.  Stored (uncompressed)
entries with the 1980 zip epoch make identical inputs produce
byte-identical wheels.  Returns the wheel bytes as a numeric row
vector plus filename and whole-archive sha256.
"""
import base64
import hashlib
import io
import re
import zipfile

_NAME = re.compile(
    r"^(?:[A-Za-z0-9]|[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9])$")
_VERSION = re.compile(r"^\d+(?:\.\d+)*(?:(?:a|b|rc|alpha|beta)\d*)?$")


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
                item_text = H["text_of"](item)
                if item_text is None:
                    raise EvalError(
                        "wheelbuild: فایل‌ها فهرست متنی‌اند")
                out.append(item_text)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError("wheelbuild: فایل‌ها فهرست متنی‌اند")

    def wheelbuild(it, a):
        if len(a) != 3:
            raise EvalError(
                "wheelbuild سه ورودی می‌خواهد: "
                "[bytes, info] = wheelbuild(name, version, files)")
        name = H["text_of"](a[0])
        version = H["text_of"](a[1])
        if name is None or not _NAME.match(name.strip()) \
                or len(name.strip()) < 1:
            raise EvalError("wheelbuild: نام بسته نامعتبر است")
        name = name.strip()
        if version is None or not _VERSION.match(version.strip()):
            raise EvalError(
                "wheelbuild: نسخهٔ بسته مانند 1.0.0 است")
        version = version.strip()
        entries = texts(a[2])
        if not entries:
            raise EvalError("wheelbuild: دست‌کم یک فایل لازم است")
        if len(entries) > 1000:
            raise EvalError("wheelbuild: فایل‌ها بیش از اندازه‌اند")
        files = {}
        for entry in entries:
            if "=" not in entry:
                raise EvalError(
                    "wheelbuild: هر فایل به صورت path=content است")
            path, content = entry.split("=", 1)
            path = path.strip()
            if not path or path.startswith("/") or "\\" in path \
                    or ".." in path.split("/") \
                    or not re.match(r"^[A-Za-z0-9_][A-Za-z0-9_./-]*$",
                                    path):
                raise EvalError(
                    f"wheelbuild: مسیر فایل نامعتبر است: {path}")
            if path in files:
                raise EvalError(
                    f"wheelbuild: فایل تکراری است: {path}")
            files[path] = content.encode("utf-8")
        norm = re.sub(r"[-_.]+", "_", name)
        dist_info = f"{norm}-{version}.dist-info"
        metadata = (
            "Metadata-Version: 2.1\n"
            f"Name: {name}\n"
            f"Version: {version}\n"
            f"Summary: {name} package\n"
            "Generator: taraz wheelbuild\n"
        ).encode("utf-8")
        wheel_meta = (
            "Wheel-Version: 1.0\n"
            "Generator: taraz wheelbuild\n"
            "Root-Is-Purelib: true\n"
            "Tag: py3-none-any\n"
        ).encode("utf-8")
        payload = dict(files)
        payload[f"{dist_info}/METADATA"] = metadata
        payload[f"{dist_info}/WHEEL"] = wheel_meta
        record_lines = []
        for path in sorted(payload):
            digest = base64.urlsafe_b64encode(
                hashlib.sha256(payload[path]).digest()
            ).rstrip(b"=").decode("ascii")
            record_lines.append(
                f"{path},sha256={digest},{len(payload[path])}")
        record_lines.append(f"{dist_info}/RECORD,,")
        record = ("\n".join(record_lines) + "\n").encode("utf-8")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w",
                             compression=zipfile.ZIP_STORED) as zf:
            for path in sorted(payload):
                info_zip = zipfile.ZipInfo(
                    path, date_time=(1980, 1, 1, 0, 0, 0))
                info_zip.external_attr = 0o644 << 16
                info_zip.compress_type = zipfile.ZIP_STORED
                zf.writestr(info_zip, payload[path])
            info_zip = zipfile.ZipInfo(
                f"{dist_info}/RECORD",
                date_time=(1980, 1, 1, 0, 0, 0))
            info_zip.external_attr = 0o644 << 16
            info_zip.compress_type = zipfile.ZIP_STORED
            zf.writestr(info_zip, record)
        blob = buffer.getvalue()
        filename = f"{norm}-{version}-py3-none-any.whl"
        fields = ["filename", "sha256", "size", "nFiles", "name",
                  "version"]
        row = {
            "filename": filename,
            "sha256": hashlib.sha256(blob).hexdigest(),
            "size": num(len(blob)),
            "nFiles": num(len(files)),
            "name": name,
            "version": version,
        }
        info = StructArray(fields, [[row]])
        byte_vector = np.array([list(blob)], dtype=float)
        return multi_out(it, [byte_vector, info])

    return {
        "wheelbuild": (
            wheelbuild,
            "[bytes, info] = wheelbuild(name, version, files)\n"
            "بستهٔ wheel واقعی و قطعی پایتون خالص را در حافظه "
            "می‌سازد: فایل‌های کاربر به صورت path=content به‌همراه "
            "METADATA و WHEEL و RECORD که چکیده‌های sha256 آن با "
            "محتوای آرشیو راستی‌آزمایی می‌شوند. ورودی‌های ذخیره‌ای "
            "با مبدأ زمانی ۱۹۸۰، ورودی یکسان را به بایت یکسان "
            "می‌رسانند. خروجی بایت‌های wheel به صورت بردار عددی و "
            "نام فایل و sha256 کل آرشیو است.\n"
            "مثال: [bytes, info] = wheelbuild('taraz', '1.0.0', {'taraz/__init__.py=VERSION = 1'})",
            (-1, 2), "ابزار توسعه"),
    }
