"""Phase 961: semantic version bumper (versionbump).

major / minor / patch bumps with an optional positive step,
prerelease increments (alpha.1 -> alpha.2, a bare label gains .1,
no prerelease gains -alpha.1 on the same core) and release
(strip prerelease and build metadata).  Build metadata never
survives a bump, exactly as semver precedence requires.
"""
import re

_SEMVER = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$")
_KINDS = ("major", "minor", "patch", "prerelease", "release")


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def versionbump(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "versionbump دو یا سه ورودی می‌خواهد: "
                "[newVersion, info] = versionbump(version, kind, step)")
        version = H["text_of"](a[0])
        kind = H["text_of"](a[1])
        if version is None or not _SEMVER.match(version.strip()):
            raise EvalError(
                "versionbump: نسخه معنایی است، مانند 1.61.0")
        if kind is None or kind.strip().lower() not in _KINDS:
            raise EvalError(
                "versionbump: گونه major یا minor یا patch یا "
                "prerelease یا release است")
        version = version.strip()
        kind = kind.strip().lower()
        step = 1
        if len(a) == 3:
            if H["text_of"](a[2]) is not None:
                raise EvalError("versionbump: گام عددی است")
            arr = H["as_array"](a[2])
            if np.iscomplexobj(arr) or arr.size != 1:
                raise EvalError("versionbump: گام اسکالر حقیقی است")
            raw = float(np.asarray(arr, dtype=float).ravel()[0])
            if raw != int(raw) or not 1 <= raw <= 1000:
                raise EvalError(
                    "versionbump: گام عدد صحیح مثبت تا ۱۰۰۰ است")
            step = int(raw)
        m = _SEMVER.match(version)
        major, minor, patch = (int(m.group(i)) for i in (1, 2, 3))
        prerelease = m.group(4) or ""
        if kind == "major":
            major, minor, patch, prerelease = \
                major + step, 0, 0, ""
        elif kind == "minor":
            minor, patch, prerelease = minor + step, 0, ""
        elif kind == "patch":
            patch, prerelease = patch + step, ""
        elif kind == "release":
            prerelease = ""
        else:  # prerelease
            if not prerelease:
                prerelease = "alpha.1"
            else:
                parts = prerelease.split(".")
                if parts[-1].isdigit():
                    parts[-1] = str(int(parts[-1]) + step)
                else:
                    parts.append(str(step))
                prerelease = ".".join(parts)
        new_version = f"{major}.{minor}.{patch}"
        if prerelease:
            new_version += f"-{prerelease}"
        fields = ["oldVersion", "newVersion", "kind", "major",
                  "minor", "patch", "prerelease", "isBreaking"]
        row = {
            "oldVersion": version,
            "newVersion": new_version,
            "kind": kind,
            "major": num(major),
            "minor": num(minor),
            "patch": num(patch),
            "prerelease": prerelease,
            "isBreaking": num(1 if kind == "major" else 0),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [new_version, info])

    return {
        "versionbump": (
            versionbump,
            "[newVersion, info] = versionbump(version, kind, step)\n"
            "نسخهٔ معنایی را افزایش می‌دهد: major و minor و patch "
            "با گام اختیاری مثبت، prerelease که شناسهٔ عددی پایانی "
            "را بالا می‌برد (alpha.1 به alpha.2 و نسخهٔ بی‌پیش‌انتشار "
            "alpha.1 می‌گیرد) و release که پیش‌انتشار و فرادادهٔ "
            "ساخت را می‌زداید. فرادادهٔ ساخت در هیچ افزایشی "
            "نمی‌ماند.\n"
            "مثال: [newVersion, info] = versionbump('1.61.0', 'minor')",
            (-1, 2), "ابزار توسعه"),
    }
