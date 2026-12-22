"""Phase 972: source distribution builder (sdistbuild).

Builds a real, deterministic .tar.gz sdist in memory from
'path=content' entries under a name-version/ root: PKG-INFO and
pyproject.toml are synthesised when absent, tar members are
sorted with uid/gid 0 and epoch mtime, and the gzip header
carries mtime 0, so identical inputs are byte-identical.
"""
import gzip
import hashlib
import io
import re
import tarfile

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
                    raise EvalError("sdistbuild: فایل‌ها متنی‌اند")
                out.append(t)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError("sdistbuild: فایل‌ها فهرست متنی‌اند")

    def sdistbuild(it, a):
        if len(a) != 3:
            raise EvalError(
                "sdistbuild سه ورودی می‌خواهد: "
                "[bytes, info] = sdistbuild(name, version, files)")
        name = H["text_of"](a[0])
        version = H["text_of"](a[1])
        if name is None or not _NAME.match(name.strip()):
            raise EvalError("sdistbuild: نام بسته نامعتبر است")
        if version is None or not _VERSION.match(version.strip()):
            raise EvalError("sdistbuild: نسخه مانند 1.0.0 است")
        name, version = name.strip(), version.strip()
        entries = texts(a[2])
        if not entries or len(entries) > 1000:
            raise EvalError(
                "sdistbuild: میان یک تا هزار فایل لازم است")
        files = {}
        for entry in entries:
            if "=" not in entry:
                raise EvalError(
                    "sdistbuild: هر فایل به صورت path=content است")
            path, content = entry.split("=", 1)
            path = path.strip()
            if not path or path.startswith("/") or "\\" in path \
                    or ".." in path.split("/") \
                    or not re.match(
                        r"^[A-Za-z0-9_][A-Za-z0-9_./-]*$", path):
                raise EvalError(
                    f"sdistbuild: مسیر نامعتبر است: {path}")
            if path in files:
                raise EvalError(f"sdistbuild: فایل تکراری: {path}")
            files[path] = content.encode("utf-8")
        generated = []
        if "PKG-INFO" not in files:
            files["PKG-INFO"] = (
                "Metadata-Version: 2.1\n"
                f"Name: {name}\nVersion: {version}\n"
                f"Summary: {name} package\n").encode("utf-8")
            generated.append("PKG-INFO")
        if "pyproject.toml" not in files:
            files["pyproject.toml"] = (
                "[build-system]\n"
                'requires = ["setuptools>=61"]\n'
                'build-backend = "setuptools.build_meta"\n\n'
                "[project]\n"
                f'name = "{name}"\nversion = "{version}"\n'
                'requires-python = ">=3.10"\n').encode("utf-8")
            generated.append("pyproject.toml")
        root = f"{name}-{version}"
        raw = io.BytesIO()
        with tarfile.open(fileobj=raw, mode="w",
                          format=tarfile.PAX_FORMAT) as tf:
            for path in sorted(files):
                data = files[path]
                member = tarfile.TarInfo(f"{root}/{path}")
                member.size = len(data)
                member.mtime = 0
                member.uid = member.gid = 0
                member.uname = member.gname = ""
                member.mode = 0o644
                tf.addfile(member, io.BytesIO(data))
        blob = gzip.compress(raw.getvalue(), compresslevel=9,
                             mtime=0)
        fields = ["filename", "sha256", "size", "nFiles",
                  "generated", "root"]
        row = {
            "filename": f"{root}.tar.gz",
            "sha256": hashlib.sha256(blob).hexdigest(),
            "size": num(len(blob)),
            "nFiles": num(len(files)),
            "generated": CellArray([[g] for g in generated]),
            "root": root,
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [np.array([list(blob)], dtype=float), info])

    return {
        "sdistbuild": (
            sdistbuild,
            "[bytes, info] = sdistbuild(name, version, files)\n"
            "بستهٔ منبع sdist واقعی و قطعی با قالب tar.gz را در "
            "حافظه می‌سازد: فایل‌های path=content زیر ریشهٔ "
            "name-version می‌نشینند و PKG-INFO و pyproject.toml "
            "اگر نباشند ساخته می‌شوند. عضوهای tar مرتب با "
            "uid و gid صفر و زمان صفر و سربرگ gzip با mtime صفر "
            "است، پس ورودی یکسان بایت یکسان می‌دهد. خروجی "
            "بایت‌ها و نام فایل و sha256 است.\n"
            "مثال: [bytes, info] = sdistbuild('taraz', '1.61.0', {'mr.py=# taraz'})",
            (-1, 2), "ابزار توسعه"),
    }
