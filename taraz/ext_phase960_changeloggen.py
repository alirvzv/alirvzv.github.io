"""Phase 960: changelog generator (changeloggen).

Turns prefixed change entries (feat:, fix:, change:, remove:,
deprecate:, security:, docs:, breaking:) into a Keep-a-Changelog
Markdown section for one release, sections in a fixed order and
entries in input order within each section.  Unprefixed entries
land in Changed.  Version must be semantic and the optional date
a real YYYY-MM-DD calendar date.
"""
import datetime
import re

_SECTIONS = ["Breaking changes", "Added", "Changed", "Deprecated",
             "Removed", "Fixed", "Security", "Documentation"]
_PREFIX = {
    "breaking": "Breaking changes",
    "feat": "Added", "feature": "Added", "add": "Added",
    "change": "Changed", "changed": "Changed",
    "perf": "Changed", "refactor": "Changed",
    "deprecate": "Deprecated", "deprecated": "Deprecated",
    "remove": "Removed", "removed": "Removed",
    "fix": "Fixed", "bugfix": "Fixed",
    "security": "Security",
    "docs": "Documentation", "doc": "Documentation",
}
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
                        "changeloggen: ورودی‌ها فهرست متنی‌اند")
                out.append(item_text)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError("changeloggen: ورودی‌ها فهرست متنی‌اند")

    def changeloggen(it, a):
        if not 1 <= len(a) <= 3:
            raise EvalError(
                "changeloggen یک تا سه ورودی می‌خواهد: "
                "[md, info] = changeloggen(entries, version, date)")
        entries = texts(a[0])
        if not entries:
            raise EvalError("changeloggen: فهرست تغییرات تهی است")
        if len(entries) > 10000:
            raise EvalError("changeloggen: تغییرات بیش از اندازه‌اند")
        version = "Unreleased"
        if len(a) >= 2:
            version = H["text_of"](a[1])
            if version is None or not _SEMVER.match(version.strip()):
                raise EvalError(
                    "changeloggen: نسخه معنایی است، مانند 1.62.0")
            version = version.strip()
        date = ""
        if len(a) == 3:
            date = H["text_of"](a[2])
            if date is None:
                raise EvalError("changeloggen: تاریخ متنی است")
            date = date.strip()
            try:
                datetime.date.fromisoformat(date)
            except ValueError:
                raise EvalError(
                    "changeloggen: تاریخ واقعی YYYY-MM-DD است")
            if not re.match(r"^\d{4}-\d{2}-\d{2}$", date):
                raise EvalError(
                    "changeloggen: تاریخ واقعی YYYY-MM-DD است")
        grouped = {section: [] for section in _SECTIONS}
        for entry in entries:
            text = entry.strip()
            if not text:
                raise EvalError("changeloggen: ورودی تهی روا نیست")
            m = re.match(r"^([A-Za-z]+)(!)?:\s*(.+)$", text)
            if m and m.group(1).lower() in _PREFIX:
                section = ("Breaking changes" if m.group(2)
                           else _PREFIX[m.group(1).lower()])
                grouped[section].append(m.group(3).strip())
            else:
                grouped["Changed"].append(text)
        heading = f"## [{version}]" + (f" - {date}" if date else "")
        out = [heading, ""]
        for section in _SECTIONS:
            if grouped[section]:
                out.append(f"### {section}")
                out.append("")
                out.extend(f"- {item}" for item in grouped[section])
                out.append("")
        md = "\n".join(out).rstrip() + "\n"
        fields = ["version", "date", "nEntries", "nAdded",
                  "nChanged", "nFixed", "nRemoved", "nDeprecated",
                  "nSecurity", "nBreaking", "nDocumentation",
                  "sections"]
        row = {
            "version": version,
            "date": date,
            "nEntries": num(len(entries)),
            "nAdded": num(len(grouped["Added"])),
            "nChanged": num(len(grouped["Changed"])),
            "nFixed": num(len(grouped["Fixed"])),
            "nRemoved": num(len(grouped["Removed"])),
            "nDeprecated": num(len(grouped["Deprecated"])),
            "nSecurity": num(len(grouped["Security"])),
            "nBreaking": num(len(grouped["Breaking changes"])),
            "nDocumentation": num(len(grouped["Documentation"])),
            "sections": CellArray(
                [[s] for s in _SECTIONS if grouped[s]]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [md, info])

    return {
        "changeloggen": (
            changeloggen,
            "[md, info] = changeloggen(entries, version, date)\n"
            "دفتر تغییرات یک انتشار را به قالب Keep a Changelog "
            "می‌سازد: ورودی‌های پیشونددار feat و fix و change و "
            "remove و deprecate و security و docs و breaking در "
            "بخش‌های ثابت و به ترتیب ورودی می‌نشینند و ورودی "
            "بی‌پیشوند در Changed می‌رود؛ نشانهٔ ! پس از پیشوند "
            "تغییر شکننده است. نسخه معنایی و تاریخ، اگر بیاید، "
            "تاریخ واقعی YYYY-MM-DD است.\n"
            "مثال: [md, info] = changeloggen({'feat: add solver', 'fix: crash'}, '1.62.0', '2026-12-22')",
            (-1, 2), "ابزار توسعه"),
    }
