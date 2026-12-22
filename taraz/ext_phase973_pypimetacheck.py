"""Phase 973: PyPI metadata checker (pypimetacheck).

Validates 'Key: Value' metadata lines the way PyPI would:
required Name/Version/Summary, PEP 440-ish version, summary
length, Requires-Python specifier, Trove classifier shape,
Description-Content-Type whitelist, Project-URL shape, contact
emails, and duplicate singleton fields.  Score starts at 100;
each issue deducts its fixed weight (missing required 25,
invalid value 15, duplicate singleton 10, unknown field 5),
floored at 0.  ok means no issue at all.
"""
import re

_NAME = re.compile(
    r"^(?:[A-Za-z0-9]|[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9])$")
_VERSION = re.compile(
    r"^(?:\d+!)?\d+(?:\.\d+)*"
    r"(?:(?:a|b|c|rc|alpha|beta|pre|preview)\d*)?"
    r"(?:\.post\d+)?(?:\.dev\d+)?(?:\+[0-9A-Za-z.]+)?$")
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_CLASSIFIER = re.compile(
    r"^[A-Z][A-Za-z0-9 ]*(?: :: [A-Za-z0-9][A-Za-z0-9 .+_-]*)+$")
_SPEC = re.compile(
    r"^(?:>=|<=|~=|==|!=|>|<)\s*\d+(?:\.\d+)*"
    r"(?:\s*,\s*(?:>=|<=|~=|==|!=|>|<)\s*\d+(?:\.\d+)*)*$")
_KNOWN = {
    "metadata-version", "name", "version", "summary",
    "description", "description-content-type", "author",
    "author-email", "maintainer", "maintainer-email",
    "license", "license-expression", "classifier",
    "requires-python", "requires-dist", "project-url",
    "home-page", "keywords", "platform", "provides-extra",
}
_SINGLETON = {
    "metadata-version", "name", "version", "summary",
    "description-content-type", "license", "requires-python",
    "home-page",
}
_CONTENT_TYPES = {
    "text/plain", "text/x-rst", "text/markdown",
    "text/markdown; variant=GFM", "text/markdown; variant=CommonMark",
}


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
            return [ln for ln in text.split("\n") if ln.strip()]
        if isinstance(value, CellArray):
            out = []
            for item in value.flat_column_major():
                t = H["text_of"](item)
                if t is None:
                    raise EvalError(
                        "pypimetacheck: خط‌ها متنی‌اند")
                out.append(t)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError("pypimetacheck: خط‌ها فهرست متنی‌اند")

    def pypimetacheck(it, a):
        if len(a) != 1:
            raise EvalError(
                "pypimetacheck یک ورودی می‌خواهد: "
                "[score, info] = pypimetacheck(lines)")
        lines = texts(a[0])
        if not lines or len(lines) > 500:
            raise EvalError(
                "pypimetacheck: میان یک تا پانصد خط لازم است")
        fields = {}
        issues = []  # (weight, text)
        for line in lines:
            if ":" not in line:
                issues.append((15, f"malformed line: {line}"))
                continue
            key, value = line.split(":", 1)
            key, value = key.strip().lower(), value.strip()
            if not key or not value:
                issues.append((15, f"empty field: {line}"))
                continue
            if key not in _KNOWN:
                issues.append((5, f"unknown field: {key}"))
            if key in _SINGLETON and key in fields:
                issues.append((10, f"duplicate field: {key}"))
            fields.setdefault(key, []).append(value)
        for required in ("name", "version", "summary"):
            if required not in fields:
                issues.append((25, f"missing {required}"))
        name = fields.get("name", [""])[0]
        version = fields.get("version", [""])[0]
        if name and not _NAME.match(name):
            issues.append((15, f"invalid name: {name}"))
        if version and not _VERSION.match(version):
            issues.append((15, f"invalid version: {version}"))
        summary = fields.get("summary", [""])[0]
        if summary and len(summary) > 512:
            issues.append((15, "summary longer than 512 chars"))
        for value in fields.get("requires-python", []):
            if not _SPEC.match(value):
                issues.append(
                    (15, f"invalid requires-python: {value}"))
        for value in fields.get("classifier", []):
            if not _CLASSIFIER.match(value):
                issues.append(
                    (15, f"invalid classifier: {value}"))
        for value in fields.get("description-content-type", []):
            if value not in _CONTENT_TYPES:
                issues.append(
                    (15, f"invalid content type: {value}"))
        for key in ("author-email", "maintainer-email"):
            for value in fields.get(key, []):
                addr = value
                if "<" in value and value.endswith(">"):
                    addr = value[value.index("<") + 1:-1].strip()
                if not _EMAIL.match(addr):
                    issues.append((15, f"invalid {key}: {value}"))
        for value in fields.get("project-url", []):
            label, sep, url = value.partition(",")
            if not sep or not label.strip() \
                    or not re.match(r"^https?://\S+$",
                                    url.strip()):
                issues.append(
                    (15, f"invalid project-url: {value}"))
        score = max(0, 100 - sum(w for w, _ in issues))
        fields_out = ["ok", "nIssues", "issues", "nFields",
                      "name", "version"]
        row = {
            "ok": num(1 if not issues else 0),
            "nIssues": num(len(issues)),
            "issues": CellArray(
                [[t] for _, t in issues[:100]]),
            "nFields": num(len(fields)),
            "name": name,
            "version": version,
        }
        info = StructArray(fields_out, [[row]])
        return multi_out(it, [num(score), info])

    return {
        "pypimetacheck": (
            pypimetacheck,
            "[score, info] = pypimetacheck(lines)\n"
            "فرادادهٔ بسته را چنان که PyPI می‌سنجد وارسی می‌کند: "
            "خط‌های Key: Value با نام و نسخه و خلاصهٔ واجب، "
            "نسخهٔ PEP 440، طول خلاصه، قید Requires-Python، قالب "
            "دسته‌بند Trove، فهرست سفید نوع محتوا، قالب "
            "Project-URL، رایانامه‌های تماس و تکرار میدان تکین. "
            "امتیاز از صد آغاز می‌شود و هر کاستی وزن ثابت خود را "
            "کم می‌کند؛ ok یعنی هیچ کاستی نیست.\n"
            "مثال: [score, info] = pypimetacheck({'Name: taraz', 'Version: 1.61.0', 'Summary: Taraz'})",
            (-1, 2), "ابزار توسعه"),
    }
