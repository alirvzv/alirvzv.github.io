"""Phase 1000: hash-signed release certificate
(releasecertificate).

The certificate binds a semantic version, the SHA-256 of the
release artifact, the measured test pass percentage and a date
into one canonical payload line, and signs it with SHA-256 over
that exact line -- anyone can recompute the signature from the
printed fields.  CERTIFIED requires a pass rate of at least 99;
below that the document is still issued, honestly marked
NOT CERTIFIED, never silently upgraded.
"""
import datetime
import hashlib
import re

_SEMVER = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$")
_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def releasecertificate(it, a):
        if not 3 <= len(a) <= 4:
            raise EvalError(
                "releasecertificate سه یا چهار ورودی می‌خواهد: "
                "[md, info] = releasecertificate(version, "
                "artifactSha256, testPassPct, date)")
        version = H["text_of"](a[0])
        if version is None or not _SEMVER.match(version.strip()):
            raise EvalError(
                "releasecertificate: نسخه معنایی است، مانند "
                "1.0.0-alpha.1")
        version = version.strip()
        artifact = H["text_of"](a[1])
        if artifact is None or not _HEX64.match(artifact.strip()):
            raise EvalError(
                "releasecertificate: درهم‌سازی مصنوع SHA-256 "
                "شصت‌وچهاررقمی هگزادسیمال است")
        artifact = artifact.strip().lower()
        if H["text_of"](a[2]) is not None:
            raise EvalError(
                "releasecertificate: نرخ قبولی تست عددی است")
        arr = H["as_array"](a[2])
        if np.iscomplexobj(arr) or np.size(arr) != 1:
            raise EvalError(
                "releasecertificate: نرخ قبولی اسکالر حقیقی است")
        pct = float(np.asarray(arr, dtype=float).ravel()[0])
        if not np.isfinite(pct) or not 0.0 <= pct <= 100.0:
            raise EvalError(
                "releasecertificate: نرخ قبولی میان صفر و صد است")
        date = "undated"
        if len(a) == 4:
            date = H["text_of"](a[3])
            if date is None or not re.match(
                    r"^\d{4}-\d{2}-\d{2}$", date.strip()):
                raise EvalError(
                    "releasecertificate: تاریخ واقعی YYYY-MM-DD "
                    "است")
            date = date.strip()
            try:
                datetime.date.fromisoformat(date)
            except ValueError:
                raise EvalError(
                    "releasecertificate: تاریخ واقعی YYYY-MM-DD "
                    "است")
        certified = pct >= 99.0
        verdict = "CERTIFIED" if certified else "NOT CERTIFIED"
        payload = (f"taraz-release|{version}|{artifact}|"
                   f"{pct:.2f}|{date}|{verdict}")
        signature = hashlib.sha256(
            payload.encode("utf-8")).hexdigest()
        out = [
            "# گواهی انتشار تراز", "",
            f"- نسخه: {version}",
            f"- درهم‌سازی مصنوع (SHA-256): `{artifact}`",
            f"- نرخ قبولی تست: {pct:.2f}٪",
            f"- تاریخ: {date}",
            f"- حکم: {verdict}",
            f"- بار مفید متعارف: `{payload}`",
            f"- امضای درهم‌سازی (SHA-256 بار مفید): "
            f"`{signature}`",
            "",
            "راستی‌آزمایی: SHA-256 رشتهٔ بار مفید متعارف بالا "
            "باید با امضا برابر شود.",
        ]
        md = "\n".join(out) + "\n"
        fields = ["version", "artifactSha256", "testPassPct",
                  "date", "certified", "verdict", "payload",
                  "signature"]
        row = {
            "version": version, "artifactSha256": artifact,
            "testPassPct": num(pct), "date": date,
            "certified": num(1 if certified else 0),
            "verdict": verdict, "payload": payload,
            "signature": signature,
        }
        return multi_out(it, [md, StructArray(fields, [[row]])])

    return {
        "releasecertificate": (
            releasecertificate,
            "[md, info] = releasecertificate(version, artifactSha256, testPassPct, date)\n"
            "گواهی انتشار با امضای درهم‌سازی: نسخهٔ معنایی و "
            "SHA-256 مصنوع و نرخ قبولی تست و تاریخ را در یک بار "
            "مفید متعارف می‌بندد و امضا SHA-256 همان رشته است تا "
            "هر کس از روی میدان‌های چاپ‌شده بازحسابش کند؛ حکم "
            "CERTIFIED نرخ قبولی دست‌کم ۹۹ می‌خواهد و پایین‌تر از "
            "آن سند صادقانه NOT CERTIFIED صادر می‌شود.\n"
            "مثال: [md, info] = releasecertificate('1.0.0-alpha.1', 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad', 100, '2026-12-22')",
            (-1, 2), "ابزار توسعه"),
    }
