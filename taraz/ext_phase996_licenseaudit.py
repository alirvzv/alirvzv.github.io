"""Phase 996: license audit (licenseaudit).

Each entry is 'package|license|usage' with usage runtime, dev or
optional.  Licenses are classified permissive, weak-copyleft,
strong-copyleft or unknown; a strong-copyleft or unknown license
at runtime blocks a permissive release, the same license in dev
tooling only warns.  Risk score is a published weighted sum,
capped at 100: runtime strong 50, runtime unknown 40, runtime
weak 10, dev/optional strong 5, dev/optional unknown 5.
"""

_PERMISSIVE = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause",
               "isc", "python-2.0", "psf-2.0", "unlicense",
               "zlib", "0bsd", "cc0-1.0"}
_WEAK = {"mpl-2.0", "lgpl-2.1", "lgpl-3.0", "epl-2.0", "eupl-1.2"}
_STRONG = {"gpl-2.0", "gpl-3.0", "agpl-3.0", "gpl-2.0-only",
           "gpl-3.0-only", "agpl-3.0-only", "sspl-1.0"}
_ALIAS = {"apache 2.0": "apache-2.0", "apache": "apache-2.0",
          "bsd": "bsd-3-clause", "gplv3": "gpl-3.0",
          "gplv2": "gpl-2.0", "lgplv3": "lgpl-3.0",
          "mplv2": "mpl-2.0", "proprietary": "proprietary"}
_USAGE = {"runtime", "dev", "optional"}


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
                        "licenseaudit: ورودی‌ها فهرست متنی‌اند")
                out.append(t)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError("licenseaudit: ورودی‌ها فهرست متنی‌اند")

    def classify(lic):
        if lic in _PERMISSIVE:
            return "permissive"
        if lic in _WEAK:
            return "weak-copyleft"
        if lic in _STRONG:
            return "strong-copyleft"
        return "unknown"

    def licenseaudit(it, a):
        if len(a) != 1:
            raise EvalError(
                "licenseaudit یک ورودی می‌خواهد: "
                "[md, info] = licenseaudit(entries)")
        entries = texts(a[0])
        if not entries or len(entries) > 10000:
            raise EvalError(
                "licenseaudit: فهرست بسته‌ها ناتهی و محدود است")
        rows, seen = [], set()
        for entry in entries:
            parts = [p.strip() for p in entry.split("|")]
            if len(parts) != 3 or not all(parts):
                raise EvalError(
                    "licenseaudit: قالب هر ورودی "
                    "'package|license|usage' است: " + entry[:50])
            package, lic, usage = parts
            if package.lower() in seen:
                raise EvalError(
                    "licenseaudit: بستهٔ تکراری است: " + package)
            seen.add(package.lower())
            usage = usage.lower()
            if usage not in _USAGE:
                raise EvalError(
                    "licenseaudit: کاربرد یکی از runtime و dev و "
                    "optional است: " + usage)
            lic_norm = _ALIAS.get(lic.lower(), lic.lower())
            rows.append((package, lic, usage, classify(lic_norm)))
        score, flagged, blocked = 0, [], 0
        for package, _lic, usage, kind in rows:
            if usage == "runtime" and kind == "strong-copyleft":
                score += 50
                flagged.append(package)
                blocked = 1
            elif usage == "runtime" and kind == "unknown":
                score += 40
                flagged.append(package)
                blocked = 1
            elif usage == "runtime" and kind == "weak-copyleft":
                score += 10
                flagged.append(package)
            elif kind in ("strong-copyleft", "unknown"):
                score += 5
                flagged.append(package)
        score = min(100, score)
        counts = {k: sum(1 for r in rows if r[3] == k) for k in
                  ("permissive", "weak-copyleft",
                   "strong-copyleft", "unknown")}
        out = ["# ممیزی مجوزها", "",
               f"امتیاز خطر: {score} از ۱۰۰ — "
               + ("انتشار مسدود است." if blocked
                  else "مانع انتشار نیست."), "",
               "| بسته | مجوز | کاربرد | رده |",
               "| --- | --- | --- | --- |"]
        for package, lic, usage, kind in rows:
            out.append(f"| {package} | {lic} | {usage} | {kind} |")
        md = "\n".join(out) + "\n"
        fields = ["nTotal", "nPermissive", "nWeakCopyleft",
                  "nStrongCopyleft", "nUnknown", "riskScore",
                  "blocked", "flagged"]
        row = {
            "nTotal": num(len(rows)),
            "nPermissive": num(counts["permissive"]),
            "nWeakCopyleft": num(counts["weak-copyleft"]),
            "nStrongCopyleft": num(counts["strong-copyleft"]),
            "nUnknown": num(counts["unknown"]),
            "riskScore": num(score), "blocked": num(blocked),
            "flagged": CellArray([[f] for f in flagged]),
        }
        return multi_out(it, [md, StructArray(fields, [[row]])])

    return {
        "licenseaudit": (
            licenseaudit,
            "[md, info] = licenseaudit(entries)\n"
            "ممیزی مجوز وابستگی‌ها: هر ورودی قالب "
            "'package|license|usage' دارد و کاربرد runtime یا dev "
            "یا optional است؛ مجوزها در رده‌های permissive و "
            "weak-copyleft و strong-copyleft و unknown می‌نشینند. "
            "مجوز قوی یا ناشناخته در runtime انتشار آزاد را مسدود "
            "می‌کند و در dev فقط هشدار است؛ امتیاز خطر جمع وزنی "
            "منتشرشده با سقف ۱۰۰ است.\n"
            "مثال: [md, info] = licenseaudit({'numpy|BSD-3-Clause|runtime', 'scipy|BSD-3-Clause|runtime'})",
            (1, 2), "ابزار توسعه"),
    }
