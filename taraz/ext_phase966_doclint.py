"""Phase 966: documentation lint (doclint).

Lints one help text against the house three-part shape: signature
line, description, and a worked example line.  A single identifier
that names a builtin lints that builtin's registered help; any
other text is linted literally, so drafts can be checked before
registration.  Score is 100 minus per-issue deductions.
"""
import re

_DEDUCTIONS = {
    "too-few-lines": 30,
    "signature": 20,
    "description": 20,
    "example": 30,
    "example-call": 10,
    "example-name": 10,
    "trailing-space": 5,
    "long-line": 5,
    "tab": 5,
}


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def doclint(it, a):
        if len(a) != 1 or H["text_of"](a[0]) is None:
            raise EvalError(
                "doclint یک ورودی متنی می‌خواهد: "
                "[score, info] = doclint('zeros')")
        text = H["text_of"](a[0])
        if not text.strip():
            raise EvalError("doclint: متن تهی است")
        target = ""
        if re.match(r"^[A-Za-z]\w*$", text.strip()):
            import mr
            if text.strip() in mr.BUILTIN_HELP:
                target = text.strip()
                text = str(mr.BUILTIN_HELP[target])
        lines = text.split("\n")
        issues = []
        if len(lines) < 3:
            issues.append("too-few-lines")
        signature = lines[0].strip() if lines else ""
        has_signature = "(" in signature and ")" in signature
        if not has_signature:
            issues.append("signature")
        example_lines = [ln.strip() for ln in lines
                         if ln.strip().startswith("مثال:")]
        has_example = bool(example_lines)
        if not has_example:
            issues.append("example")
        description = " ".join(
            ln.strip() for ln in lines[1:]
            if ln.strip() and not ln.strip().startswith("مثال:"))
        has_description = len(description) >= 10
        if not has_description:
            issues.append("description")
        if has_example:
            example = example_lines[0][len("مثال:"):].strip()
            if "(" not in example:
                issues.append("example-call")
            if target and not re.search(
                    r"\b" + re.escape(target) + r"\s*\(", example):
                issues.append("example-name")
        if any(ln != ln.rstrip() for ln in lines):
            issues.append("trailing-space")
        if any(len(ln) > 400 for ln in lines):
            issues.append("long-line")
        if "\t" in text:
            issues.append("tab")
        score = max(0.0, 100.0 - sum(_DEDUCTIONS[i] for i in issues))
        fields = ["issues", "nIssues", "hasSignature",
                  "hasDescription", "hasExample", "nLines", "target"]
        row = {
            "issues": CellArray([[i] for i in issues]),
            "nIssues": num(len(issues)),
            "hasSignature": num(1 if has_signature else 0),
            "hasDescription": num(1 if has_description else 0),
            "hasExample": num(1 if has_example else 0),
            "nLines": num(len(lines)),
            "target": target,
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(score), info])

    return {
        "doclint": (
            doclint,
            "[score, info] = doclint(text)\n"
            "لینت مستندات بر قالب سه‌بخشی خانه: خط امضا، توضیح و "
            "خط مثال اجراشدنی. شناسهٔ یگانه‌ای که نام تابع داخلی "
            "باشد راهنمای ثبت‌شدهٔ همان تابع را می‌سنجد و هر متن "
            "دیگر عیناً سنجیده می‌شود تا پیش‌نویس پیش از ثبت وارسی "
            "شود. امتیاز از صد با کسر هر یافته به دست می‌آید.\n"
            "مثال: [score, info] = doclint('zeros')",
            (-1, 2), "ابزار توسعه"),
    }
