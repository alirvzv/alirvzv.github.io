"""Phase 993: known-limitations document (knownlimitsgen).

Each entry is 'area|severity|description|workaround' with
severity low/medium/high/critical.  The document lists limits
worst-first (severity, then area, then input order) so a reader
meets the dangerous ones before the cosmetic ones; a workaround
of '-' or 'none' counts as no workaround.
"""
import re

_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3}
_LABEL = {"critical": "بحرانی", "high": "مهم",
          "medium": "میانی", "low": "کم"}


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
                        "knownlimitsgen: ورودی‌ها فهرست متنی‌اند")
                out.append(t)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError("knownlimitsgen: ورودی‌ها فهرست متنی‌اند")

    def knownlimitsgen(it, a):
        if len(a) != 1:
            raise EvalError(
                "knownlimitsgen یک ورودی می‌خواهد: "
                "[md, info] = knownlimitsgen(entries)")
        entries = texts(a[0])
        if not entries or len(entries) > 10000:
            raise EvalError(
                "knownlimitsgen: فهرست محدودیت‌ها ناتهی و محدود است")
        rows = []
        seen = set()
        for i, entry in enumerate(entries):
            parts = [p.strip() for p in entry.split("|")]
            if len(parts) != 4 or not all(parts):
                raise EvalError(
                    "knownlimitsgen: قالب هر ورودی "
                    "'area|severity|description|workaround' است: "
                    + entry[:50])
            area, severity, desc, workaround = parts
            severity = severity.lower()
            if severity not in _RANK:
                raise EvalError(
                    "knownlimitsgen: شدت یکی از low و medium و "
                    "high و critical است: " + severity)
            if desc.lower() in seen:
                raise EvalError(
                    "knownlimitsgen: شرح تکراری است: " + desc[:40])
            seen.add(desc.lower())
            has_workaround = workaround.lower() not in (
                "-", "none", "ندارد")
            rows.append((i, area, severity, desc, workaround,
                         has_workaround))
        rows.sort(key=lambda r: (_RANK[r[2]], r[1].lower(), r[0]))
        out = ["# محدودیت‌های شناخته‌شده", "",
               "محدودیت‌ها از بحرانی‌ترین آغاز می‌شوند.", "",
               "| حوزه | شدت | شرح | راه‌حل موقت |",
               "| --- | --- | --- | --- |"]
        for _i, area, severity, desc, workaround, _hw in rows:
            cells = [c.replace("|", "\\|") for c in
                     (area, _LABEL[severity], desc, workaround)]
            out.append("| " + " | ".join(cells) + " |")
        md = "\n".join(out) + "\n"
        counts = {s: sum(1 for r in rows if r[2] == s)
                  for s in _RANK}
        worst = rows[0][2]
        fields = ["nTotal", "nCritical", "nHigh", "nMedium",
                  "nLow", "nWithWorkaround", "nWithoutWorkaround",
                  "worstSeverity", "areas"]
        row = {
            "nTotal": num(len(rows)),
            "nCritical": num(counts["critical"]),
            "nHigh": num(counts["high"]),
            "nMedium": num(counts["medium"]),
            "nLow": num(counts["low"]),
            "nWithWorkaround": num(
                sum(1 for r in rows if r[5])),
            "nWithoutWorkaround": num(
                sum(1 for r in rows if not r[5])),
            "worstSeverity": worst,
            "areas": CellArray([[r[1]] for r in rows]),
        }
        return multi_out(it, [md, StructArray(fields, [[row]])])

    return {
        "knownlimitsgen": (
            knownlimitsgen,
            "[md, info] = knownlimitsgen(entries)\n"
            "سند محدودیت‌های شناخته‌شده را می‌سازد: هر ورودی قالب "
            "'area|severity|description|workaround' دارد و شدت یکی "
            "از low و medium و high و critical است؛ جدول از "
            "بحرانی‌ترین محدودیت آغاز می‌شود و راه‌حل موقتِ '-' یا "
            "'none' بی‌راه‌حل شمرده می‌شود. شرح تکراری رد می‌شود.\n"
            "مثال: [md, info] = knownlimitsgen({'solver|high|no sparse LU|use dense', 'plot|low|no 3D view|-'})",
            (1, 2), "ابزار توسعه"),
    }
