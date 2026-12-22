"""Phase 265: Semantic Versioning 2.0.0 (semverparse, semvercmp,
semvervalid).

Strict parsing: MAJOR.MINOR.PATCH with optional -prerelease and
+build, no leading zeroes in numeric identifiers.  Precedence follows
semver.org section 11 exactly (a prerelease precedes its release;
numeric identifiers compare numerically and rank below alphanumeric
ones; build metadata is ignored for precedence).
"""
import re

_SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-((?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$")


def _parse(text):
    m = _SEMVER_RE.match(text.strip())
    if m is None:
        return None
    major, minor, patch, pre, build = m.groups()
    return (int(major), int(minor), int(patch),
            pre.split(".") if pre else [], build or "")


def _precedence_key(parsed):
    major, minor, patch, pre, _build = parsed
    if not pre:
        # A release outranks every prerelease of the same version.
        pre_key = (1,)
    else:
        # Numeric identifiers: (0, value); alphanumeric: (1, text) --
        # numeric ranks below alphanumeric, per semver.org 11.4.3.
        pre_key = (0, tuple(
            (0, int(p), "") if p.isdigit() else (1, 0, p) for p in pre))
    return (major, minor, patch, pre_key)


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def parsed(name, v):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"{name}: نسخه باید رشتهٔ متنی باشد، "
                            "مانند '1.2.3'")
        p = _parse(t)
        if p is None:
            raise EvalError(f"{name}: نسخهٔ معنایی نامعتبر '{t}'؛ قالب "
                            "درست MAJOR.MINOR.PATCH با پیش‌انتشار و "
                            "ساخت اختیاری است، مانند '1.2.3-rc.1+build5'")
        return p

    def semverparse(it, a):
        if len(a) != 1:
            raise EvalError("semverparse یک ورودی می‌خواهد: "
                            "v = semverparse('1.2.3')")
        major, minor, patch, pre, build = parsed("semverparse", a[0])
        fields = ["major", "minor", "patch", "prerelease", "build",
                  "isPrerelease"]
        row = {
            "major": np.array([[float(major)]]),
            "minor": np.array([[float(minor)]]),
            "patch": np.array([[float(patch)]]),
            "prerelease": ".".join(pre),
            "build": build,
            "isPrerelease": H["logical_scalar"](bool(pre)),
        }
        return StructArray(fields, [[row]])

    def semvercmp(it, a):
        if len(a) != 2:
            raise EvalError("semvercmp دو ورودی می‌خواهد: "
                            "c = semvercmp('1.2.3', '1.3.0')")
        ka = _precedence_key(parsed("semvercmp", a[0]))
        kb = _precedence_key(parsed("semvercmp", a[1]))
        return np.array([[float((ka > kb) - (ka < kb))]])

    def semvervalid(it, a):
        if len(a) != 1:
            raise EvalError("semvervalid یک ورودی می‌خواهد: "
                            "ok = semvervalid('1.2.3')")
        t = H["text_of"](a[0])
        if t is None:
            raise EvalError("semvervalid: نسخه باید رشتهٔ متنی باشد")
        return H["logical_scalar"](_parse(t) is not None)

    return {
        "semverparse": (
            semverparse,
            "v = semverparse(version)\n"
            "تجزیهٔ سخت‌گیرانهٔ نسخهٔ معنایی (SemVer 2.0) به ساختار "
            "major و minor و patch و prerelease و build و isPrerelease؛ "
            "قالب نادرست یا صفر پیشرو خطاست.\n"
            "مثال: v = semverparse('1.2.3-rc.1+build5')",
            (1, 1), "ابزار توسعه"),
        "semvercmp": (
            semvercmp,
            "c = semvercmp(a, b)\n"
            "مقایسهٔ تقدم دو نسخهٔ معنایی: ‎-1‎ اگر a پیش‌تر، 0 اگر "
            "هم‌تقدم و 1 اگر a پس‌تر باشد. پیش‌انتشار پیش از انتشار "
            "نهایی می‌آید و فرادادهٔ ساخت در تقدم بی‌اثر است.\n"
            "مثال: c = semvercmp('1.0.0-alpha', '1.0.0')",
            (2, 1), "ابزار توسعه"),
        "semvervalid": (
            semvervalid,
            "ok = semvervalid(version)\n"
            "درستی قالب نسخهٔ معنایی را بی‌خطا می‌سنجد و منطقی "
            "برمی‌گرداند؛ برای تجزیهٔ کامل semverparse را به کار ببر.\n"
            "مثال: ok = semvervalid('2.0.0')",
            (1, 1), "ابزار توسعه"),
    }
