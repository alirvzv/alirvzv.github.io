"""Phase 980: release manifest with hashes (releasemanifest).

Hashes 'path=content' release files into a sorted manifest
('sha256  size  path' per line) plus a Merkle root over the
file digests: leaves are the raw sha256 digests in path order,
parents are sha256(left||right), an odd leaf is duplicated.
An optional expected root is verified and reported as matches.
"""
import hashlib
import re


def _merkle(digests):
    level = list(digests)
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else left
            nxt.append(hashlib.sha256(left + right).digest())
        level = nxt
    return level[0].hex()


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
                    raise EvalError(
                        "releasemanifest: فایل‌ها متنی‌اند")
                out.append(t)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError("releasemanifest: فایل‌ها فهرست متنی‌اند")

    def releasemanifest(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "releasemanifest یک یا دو ورودی می‌خواهد: "
                "[manifest, info] = releasemanifest(files, root)")
        entries = texts(a[0])
        if not entries or len(entries) > 10000:
            raise EvalError(
                "releasemanifest: میان یک تا ده‌هزار فایل")
        expected = ""
        if len(a) == 2:
            expected = H["text_of"](a[1])
            if expected is None or not re.match(
                    r"^[0-9a-fA-F]{64}$", expected.strip()):
                raise EvalError(
                    "releasemanifest: ریشهٔ مورد انتظار "
                    "sha256 شصت‌وچهار نویسه‌ای است")
            expected = expected.strip().lower()
        files = {}
        for entry in entries:
            if "=" not in entry:
                raise EvalError(
                    "releasemanifest: هر فایل به صورت "
                    "path=content است")
            path, content = entry.split("=", 1)
            path = path.strip()
            if not path or path.startswith("/") or "\\" in path \
                    or ".." in path.split("/") \
                    or not re.match(
                        r"^[A-Za-z0-9_][A-Za-z0-9_./-]*$", path):
                raise EvalError(
                    f"releasemanifest: مسیر نامعتبر: {path}")
            if path in files:
                raise EvalError(
                    f"releasemanifest: فایل تکراری: {path}")
            files[path] = content.encode("utf-8")
        paths = sorted(files)
        digests = [hashlib.sha256(files[p]).digest()
                   for p in paths]
        root = _merkle(digests)
        manifest = "".join(
            f"{d.hex()}  {len(files[p])}  {p}\n"
            for p, d in zip(paths, digests))
        fields = ["root", "nFiles", "totalBytes", "matches",
                  "paths"]
        row = {
            "root": root,
            "nFiles": num(len(paths)),
            "totalBytes": num(sum(len(files[p]) for p in paths)),
            "matches": num(1 if expected and expected == root
                           else 0),
            "paths": CellArray([[p] for p in paths]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [manifest, info])

    return {
        "releasemanifest": (
            releasemanifest,
            "[manifest, info] = releasemanifest(files, root)\n"
            "مانیفست انتشار را از فایل‌های path=content با "
            "درهم‌سازی هر فایل می‌سازد: خط‌های مرتب "
            "sha256 و اندازه و مسیر، به‌همراه ریشهٔ مرکل روی "
            "چکیده‌ها؛ برگ‌ها چکیدهٔ خام به ترتیب مسیرند، والد "
            "sha256 چسبیدهٔ دو فرزند است و برگ تنها تکثیر "
            "می‌شود. ریشهٔ مورد انتظار اختیاری وارسی و در "
            "matches گزارش می‌شود تا دست‌کاری هر فایل آشکار شود.\n"
            "مثال: [manifest, info] = releasemanifest({'taraz-1.61.0.tar.gz=abc', 'taraz-1.61.0-py3-none-any.whl=def'})",
            (-1, 2), "ابزار توسعه"),
    }
