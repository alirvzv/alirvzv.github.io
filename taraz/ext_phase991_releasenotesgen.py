"""Phase 991: user-facing release notes generator (releasenotesgen).

Distinct from changeloggen (developer Keep-a-Changelog): this builds
the announcement document for users of an alpha release, with
highlight / feature / fix / breaking / upgrade / note sections,
a reading-time estimate and an upgrade-required flag that is set
by any breaking or upgrade entry.
"""
import datetime
import math
import re

_SECTIONS = [
    ("highlight", "نکات برجسته"),
    ("feature", "قابلیت‌های تازه"),
    ("fix", "رفع اشکال‌ها"),
    ("breaking", "تغییرات شکننده"),
    ("upgrade", "راهنمای ارتقا"),
    ("note", "یادداشت‌ها"),
]
_ALIAS = {"feat": "feature", "new": "feature", "bugfix": "fix",
          "break": "breaking", "migration": "upgrade",
          "known": "note", "caveat": "note"}
_SEMVER = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$")


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]

    def num(x):
        return np.array([[float(x)]])

    def texts(value, label):
        text = H["text_of"](value)
        if text is not None:
            return [text]
        if isinstance(value, CellArray):
            out = []
            for item in value.flat_column_major():
                t = H["text_of"](item)
                if t is None:
                    raise EvalError(
                        f"releasenotesgen: {label} فهرست متنی است")
                out.append(t)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError(f"releasenotesgen: {label} فهرست متنی است")

    def releasenotesgen(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "releasenotesgen دو یا سه ورودی می‌خواهد: "
                "[md, info] = releasenotesgen(entries, version, date)")
        entries = texts(a[0], "entries")
        if not entries or len(entries) > 10000:
            raise EvalError(
                "releasenotesgen: فهرست ورودی‌ها ناتهی و محدود است")
        version = H["text_of"](a[1])
        if version is None or not _SEMVER.match(version.strip()):
            raise EvalError(
                "releasenotesgen: نسخه معنایی است، مانند 1.0.0-alpha.1")
        version = version.strip()
        date = ""
        if len(a) == 3:
            date = H["text_of"](a[2])
            if date is None or not re.match(r"^\d{4}-\d{2}-\d{2}$",
                                            date.strip()):
                raise EvalError(
                    "releasenotesgen: تاریخ واقعی YYYY-MM-DD است")
            date = date.strip()
            try:
                datetime.date.fromisoformat(date)
            except ValueError:
                raise EvalError(
                    "releasenotesgen: تاریخ واقعی YYYY-MM-DD است")
        grouped = {k: [] for k, _ in _SECTIONS}
        for entry in entries:
            text = entry.strip()
            if not text:
                raise EvalError("releasenotesgen: ورودی تهی روا نیست")
            m = re.match(r"^([A-Za-z]+):\s*(.+)$", text)
            if not m:
                raise EvalError(
                    "releasenotesgen: هر ورودی پیشوند می‌خواهد "
                    "(highlight/feature/fix/breaking/upgrade/note): "
                    + text[:40])
            key = _ALIAS.get(m.group(1).lower(), m.group(1).lower())
            if key not in grouped:
                raise EvalError(
                    "releasenotesgen: پیشوند ناشناخته: "
                    + m.group(1))
            grouped[key].append(m.group(2).strip())
        if not grouped["highlight"] and not grouped["feature"]:
            raise EvalError(
                "releasenotesgen: یادداشت انتشار دست‌کم یک "
                "highlight یا feature می‌خواهد")
        title = f"# یادداشت انتشار نسخهٔ {version}"
        if date:
            title += f" — {date}"
        out = [title, ""]
        if "alpha" in version or "beta" in version:
            out += ["> این نسخه پیش‌نمایش است؛ رفتار آن ممکن است "
                    "پیش از انتشار نهایی تغییر کند.", ""]
        for key, label in _SECTIONS:
            if grouped[key]:
                out += [f"## {label}", ""]
                out += [f"- {item}" for item in grouped[key]]
                out.append("")
        md = "\n".join(out).rstrip() + "\n"
        words = len(md.split())
        fields = ["version", "date", "nEntries", "nHighlight",
                  "nFeature", "nFix", "nBreaking", "nUpgrade",
                  "nNote", "upgradeRequired", "wordCount",
                  "readingMinutes", "sections"]
        row = {
            "version": version, "date": date,
            "nEntries": num(len(entries)),
            "nHighlight": num(len(grouped["highlight"])),
            "nFeature": num(len(grouped["feature"])),
            "nFix": num(len(grouped["fix"])),
            "nBreaking": num(len(grouped["breaking"])),
            "nUpgrade": num(len(grouped["upgrade"])),
            "nNote": num(len(grouped["note"])),
            "upgradeRequired": num(
                1 if grouped["breaking"] or grouped["upgrade"]
                else 0),
            "wordCount": num(words),
            "readingMinutes": num(max(1, math.ceil(words / 200))),
            "sections": CellArray(
                [[label] for k, label in _SECTIONS if grouped[k]]),
        }
        return multi_out(it, [md, StructArray(fields, [[row]])])

    return {
        "releasenotesgen": (
            releasenotesgen,
            "[md, info] = releasenotesgen(entries, version, date)\n"
            "یادداشت انتشار کاربرمحور نسخهٔ آلفا را می‌سازد: هر ورودی "
            "پیشوند highlight یا feature یا fix یا breaking یا "
            "upgrade یا note دارد و در بخش فارسی خودش می‌نشیند؛ "
            "نسخهٔ alpha یا beta هشدار پیش‌نمایش می‌گیرد و هر "
            "breaking یا upgrade پرچم upgradeRequired را برمی‌افرازد. "
            "دست‌کم یک highlight یا feature واجب است و زمان خواندن "
            "با نرخ ۲۰۰ واژه در دقیقه برآورد می‌شود.\n"
            "مثال: [md, info] = releasenotesgen({'highlight: solver', 'fix: crash'}, '1.0.0-alpha.1', '2026-12-22')",
            (-1, 2), "ابزار توسعه"),
    }
