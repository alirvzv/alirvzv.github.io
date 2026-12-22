"""Phase 997: static code security scan (codesecurityscan).

Line-based rules over source text handed in as a cell list; the
scanner never executes what it reads.  Rules: eval/exec, shell
execution, unsafe deserialization, unsafe yaml load, weak hash,
hardcoded secret, SQL string formatting, bare except and
predictable randomness.  Score is 100 minus severity weights
(critical 25, high 15, medium 8, low 3), floored at zero.
Comment lines are skipped so documentation of a bad pattern is
not itself a finding.
"""
import re

_RULES = [
    ("eval-exec", "critical",
     re.compile(r"\b(eval|exec)\s*\(")),
    ("shell-exec", "critical",
     re.compile(r"\b(os\.system|os\.popen|commands\.getoutput)\s*\("
                r"|shell\s*=\s*True")),
    ("unsafe-deserialize", "critical",
     re.compile(r"\b(pickle\.loads?|marshal\.loads?|"
                r"dill\.loads?|shelve\.open)\s*\(")),
    ("unsafe-yaml", "high",
     re.compile(r"\byaml\.load\s*\((?![^)]*SafeLoader)")),
    ("hardcoded-secret", "high",
     re.compile(r"(?i)\b(password|passwd|secret|api_key|apikey|"
                r"access_token)\s*=\s*['\"][^'\"]{4,}['\"]")),
    ("sql-format", "high",
     re.compile(r"(?i)\b(select|insert|update|delete)\b[^'\"]*"
                r"['\"]\s*(%|\.format\s*\(|\+)")),
    ("weak-hash", "medium",
     re.compile(r"\bhashlib\.(md5|sha1)\s*\(")),
    ("bare-except", "low",
     re.compile(r"^\s*except\s*:")),
    ("predictable-random", "low",
     re.compile(r"\brandom\.(random|randint|choice)\s*\(")),
]
_WEIGHT = {"critical": 25, "high": 15, "medium": 8, "low": 3}
_PLACEHOLDER = ("changeme", "example", "placeholder", "xxxx",
                "your-", "test")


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
            return text.splitlines()
        if isinstance(value, CellArray):
            out = []
            for item in value.flat_column_major():
                t = H["text_of"](item)
                if t is None:
                    raise EvalError(
                        "codesecurityscan: ورودی فهرست خط‌های "
                        "متنی است")
                out.append(t)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError(
            "codesecurityscan: ورودی فهرست خط‌های متنی است")

    def codesecurityscan(it, a):
        if len(a) != 1:
            raise EvalError(
                "codesecurityscan یک ورودی می‌خواهد: "
                "[score, info] = codesecurityscan(lines)")
        lines = texts(a[0])
        if not lines or len(lines) > 100000:
            raise EvalError(
                "codesecurityscan: خط‌های کد ناتهی و محدودند")
        findings = []
        for lineno, line in enumerate(lines, 1):
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "%", "//")):
                continue
            for rule, severity, pattern in _RULES:
                m = pattern.search(line)
                if not m:
                    continue
                if rule == "hardcoded-secret" and any(
                        p in line.lower() for p in _PLACEHOLDER):
                    continue
                findings.append((lineno, rule, severity))
        counts = {s: sum(1 for f in findings if f[2] == s)
                  for s in _WEIGHT}
        score = max(0, 100 - sum(_WEIGHT[f[2]] for f in findings))
        fields = ["clean", "nLines", "nFindings", "nCritical",
                  "nHigh", "nMedium", "nLow", "findings"]
        row = {
            "clean": num(1 if not findings else 0),
            "nLines": num(len(lines)),
            "nFindings": num(len(findings)),
            "nCritical": num(counts["critical"]),
            "nHigh": num(counts["high"]),
            "nMedium": num(counts["medium"]),
            "nLow": num(counts["low"]),
            "findings": CellArray(
                [[f"{ln}:{rule}:{sev}"]
                 for ln, rule, sev in findings]),
        }
        return multi_out(it, [num(score),
                              StructArray(fields, [[row]])])

    return {
        "codesecurityscan": (
            codesecurityscan,
            "[score, info] = codesecurityscan(lines)\n"
            "پویش امنیتی ایستای کد، خط‌به‌خط و بدون اجرا: eval و "
            "exec و اجرای پوسته و pickle و yaml.load ناامن و راز "
            "سخت‌کدشده و قالب‌بندی رشته‌ای SQL و هش ضعیف و except "
            "برهنه و تصادف پیش‌بینی‌پذیر را با شمارهٔ خط و شدت "
            "گزارش می‌کند؛ خط‌های توضیح نادیده گرفته می‌شوند و "
            "امتیاز از ۱۰۰ با وزن شدت کم می‌شود.\n"
            "مثال: [score, info] = codesecurityscan({'x = 1', 'y = x + 2'})",
            (1, 2), "ابزار توسعه"),
    }
