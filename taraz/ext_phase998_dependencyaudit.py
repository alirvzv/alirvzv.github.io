"""Phase 998: dependency freshness audit (dependencyaudit).

Each entry is 'name|current|latest' or
'name|current|latest|vulnerabilities'.  Versions compare as
numeric semver cores with a prerelease below its release; the
bump kind (major/minor/patch/prerelease) and the known
vulnerability count feed a published risk score capped at 100:
major 15, minor 5, patch 2, prerelease 2, each vulnerability 20.
A current version ahead of latest is reported, not hidden.
"""
import re

_SEMVER = re.compile(
    r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$")
_BUMP_RISK = {"major": 15, "minor": 5, "patch": 2,
              "prerelease": 2, "current": 0, "ahead": 0}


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
                        "dependencyaudit: ورودی‌ها فهرست متنی‌اند")
                out.append(t)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError("dependencyaudit: ورودی‌ها فهرست متنی‌اند")

    def parse(version, package):
        m = _SEMVER.match(version)
        if not m:
            raise EvalError(
                f"dependencyaudit: نسخهٔ {package} معنایی است: "
                + version)
        core = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return core, m.group(4)

    def bump_kind(cur, cur_pre, lat, lat_pre):
        if cur == lat:
            if cur_pre and not lat_pre:
                return "prerelease"
            if lat_pre and not cur_pre:
                return "ahead"
            return "current"
        if cur > lat:
            return "ahead"
        if cur[0] != lat[0]:
            return "major"
        if cur[1] != lat[1]:
            return "minor"
        return "patch"

    def dependencyaudit(it, a):
        if len(a) != 1:
            raise EvalError(
                "dependencyaudit یک ورودی می‌خواهد: "
                "[md, info] = dependencyaudit(entries)")
        entries = texts(a[0])
        if not entries or len(entries) > 10000:
            raise EvalError(
                "dependencyaudit: فهرست وابستگی‌ها ناتهی و "
                "محدود است")
        rows, seen = [], set()
        for entry in entries:
            parts = [p.strip() for p in entry.split("|")]
            if len(parts) not in (3, 4) or not all(parts[:3]):
                raise EvalError(
                    "dependencyaudit: قالب هر ورودی "
                    "'name|current|latest|vulns' است: "
                    + entry[:50])
            name, current, latest = parts[:3]
            if name.lower() in seen:
                raise EvalError(
                    "dependencyaudit: وابستگی تکراری است: " + name)
            seen.add(name.lower())
            vulns = 0
            if len(parts) == 4:
                if not re.match(r"^\d+$", parts[3]):
                    raise EvalError(
                        "dependencyaudit: شمار آسیب‌پذیری عدد "
                        "صحیح نامنفی است: " + parts[3])
                vulns = int(parts[3])
            cur, cur_pre = parse(current, name)
            lat, lat_pre = parse(latest, name)
            kind = bump_kind(cur, cur_pre, lat, lat_pre)
            risk = _BUMP_RISK[kind] + 20 * vulns
            rows.append((name, current, latest, kind, vulns,
                         risk))
        rows.sort(key=lambda r: (-r[5], r[0].lower()))
        score = min(100, sum(r[5] for r in rows))
        counts = {k: sum(1 for r in rows if r[3] == k)
                  for k in _BUMP_RISK}
        outdated = [r[0] for r in rows
                    if r[3] in ("major", "minor", "patch",
                                "prerelease")]
        out = ["# ممیزی وابستگی‌ها", "",
               f"امتیاز خطر: {score} از ۱۰۰", "",
               "| بسته | کنونی | تازه‌ترین | گونه | آسیب‌پذیری |",
               "| --- | --- | --- | --- | --- |"]
        for name, current, latest, kind, vulns, _r in rows:
            out.append(f"| {name} | {current} | {latest} | "
                       f"{kind} | {vulns} |")
        md = "\n".join(out) + "\n"
        fields = ["nTotal", "nCurrent", "nOutdated", "nMajor",
                  "nMinor", "nPatch", "nAhead", "nVulnerabilities",
                  "riskScore", "outdated"]
        row = {
            "nTotal": num(len(rows)),
            "nCurrent": num(counts["current"]),
            "nOutdated": num(len(outdated)),
            "nMajor": num(counts["major"]),
            "nMinor": num(counts["minor"]),
            "nPatch": num(counts["patch"]),
            "nAhead": num(counts["ahead"]),
            "nVulnerabilities": num(sum(r[4] for r in rows)),
            "riskScore": num(score),
            "outdated": CellArray([[o] for o in outdated]),
        }
        return multi_out(it, [md, StructArray(fields, [[row]])])

    return {
        "dependencyaudit": (
            dependencyaudit,
            "[md, info] = dependencyaudit(entries)\n"
            "ممیزی تازگی وابستگی‌ها: هر ورودی قالب "
            "'name|current|latest' یا با شمار آسیب‌پذیری شناخته‌شده "
            "در ستون چهارم است؛ نسخه‌ها عددی سنجیده می‌شوند و "
            "پیش‌انتشار زیر انتشار خودش است. گونهٔ به‌روزرسانی "
            "(major و minor و patch) و آسیب‌پذیری‌ها امتیاز خطر "
            "منتشرشده با سقف ۱۰۰ را می‌سازند و نسخهٔ جلوتر از "
            "تازه‌ترین پنهان نمی‌شود.\n"
            "مثال: [md, info] = dependencyaudit({'numpy|1.26.0|2.0.0|0', 'scipy|1.11.0|1.11.0|0'})",
            (1, 2), "ابزار توسعه"),
    }
