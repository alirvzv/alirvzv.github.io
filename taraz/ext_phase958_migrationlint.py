"""Phase 958: migration lint (migrationlint).

Line-based lint for MATLAB code being migrated to Taraz (or kept
healthy in MATLAB): eval-family calls, str2num, legacy date
functions, clear all, global state, empty-char and NaN equality
comparisons, string feval, interactive input, deprecated string
helpers and blanket warning suppression.  Each finding carries its
rule id, line number, severity and a Persian remedy.  The score is
100 minus 15/8/3 points per high/medium/low finding.
"""
import re

_RULES = [
    ("eval", "high", r"\b(eval|evalin|assignin)\s*\(",
     "eval را با فراخوانی مستقیم یا دستگیرهٔ تابع جایگزین کن"),
    ("str2num", "medium", r"\bstr2num\s*\(",
     "str2num در درون eval اجرا می‌کند؛ str2double به کار ببر"),
    ("legacy-date", "low", r"\b(datenum|datestr|datevec)\s*\(",
     "به جای datenum و datestr از datetime بهره بگیر"),
    ("clear-all", "medium", r"\bclear\s+(all|classes|functions)\b",
     "clear all وضعیت را پنهان می‌کند؛ متغیرها را نام‌برده پاک کن"),
    ("global", "medium", r"(?m)^\s*global\s+\w",
     "global وابستگی پنهان می‌سازد؛ مقدار را ورودی تابع کن"),
    ("empty-char-compare", "high",
     r"(==|~=)\s*''|''\s*(==|~=)",
     "مقایسه با '' نادرست است؛ isempty به کار ببر"),
    ("nan-compare", "high", r"(==|~=)\s*NaN\b|\bNaN\s*(==|~=)",
     "NaN با هیچ چیز برابر نیست؛ isnan به کار ببر"),
    ("string-feval", "medium", r"\bfeval\s*\(\s*['\"]",
     "feval رشته‌ای را با دستگیرهٔ تابع جایگزین کن"),
    ("interactive-input", "low", r"\binput\s*\(",
     "input تعاملی اسکریپت را در اجرا خودکار می‌شکند؛ ورودی تابعش کن"),
    ("deprecated-string", "medium",
     r"\b(isstr|strmatch|setstr)\s*\(",
     "تابع رشته‌ای منسوخ است؛ ischar یا startsWith به کار ببر"),
    ("warning-off-all", "medium", r"\bwarning\s*\(\s*['\"]off['\"]\s*,\s*['\"]all['\"]",
     "خاموش‌کردن همهٔ هشدارها خطای واقعی را پنهان می‌کند"),
]
_SEVERITY_COST = {"high": 15, "medium": 8, "low": 3}


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def migrationlint(it, a):
        if len(a) != 1 or H["text_of"](a[0]) is None:
            raise EvalError(
                "migrationlint یک ورودی متنی می‌خواهد: "
                "[nIssues, info] = migrationlint(code)")
        code = H["text_of"](a[0])
        if not code.strip():
            raise EvalError("migrationlint: کد تهی است")
        if len(code) > 2000000:
            raise EvalError("migrationlint: کد بیش از اندازه بزرگ است")
        findings = []
        for lineno, line in enumerate(code.split("\n"), start=1):
            # Comments never trigger a rule.
            stripped = line.split("%", 1)[0]
            if not stripped.strip():
                continue
            for rule, severity, pattern, remedy in _RULES:
                if re.search(pattern, stripped):
                    findings.append((lineno, rule, severity, remedy))
        findings.sort(key=lambda f: (f[0], f[1]))
        counts = {s: sum(1 for f in findings if f[2] == s)
                  for s in _SEVERITY_COST}
        score = max(0.0, 100.0 - sum(
            _SEVERITY_COST[f[2]] for f in findings))
        fields = ["rules", "lines", "severities", "messages",
                  "nHigh", "nMedium", "nLow", "score", "nLines"]
        row = {
            "rules": CellArray([[f[1]] for f in findings]),
            "lines": (np.array([[f[0]] for f in findings],
                               dtype=float)
                      if findings else np.zeros((0, 1))),
            "severities": CellArray([[f[2]] for f in findings]),
            "messages": CellArray([[f[3]] for f in findings]),
            "nHigh": num(counts["high"]),
            "nMedium": num(counts["medium"]),
            "nLow": num(counts["low"]),
            "score": num(score),
            "nLines": num(code.count("\n") + 1),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(len(findings)), info])

    return {
        "migrationlint": (
            migrationlint,
            "[nIssues, info] = migrationlint(code)\n"
            "لینت مهاجرت کد متلب به تراز: فراخوانی‌های eval و "
            "str2num، توابع تاریخ قدیمی، clear all، global، مقایسهٔ "
            "برابری با '' و NaN، feval رشته‌ای، input تعاملی، توابع "
            "رشته‌ای منسوخ و خاموش‌کردن همهٔ هشدارها. هر یافته "
            "شناسهٔ قاعده، شمارهٔ خط، شدت و درمان فارسی دارد و "
            "امتیاز از صد با کسر ۱۵ و ۸ و ۳ به ازای شدت بالا و "
            "میانی و پایین به دست می‌آید. توضیح‌ها قاعده‌ای را "
            "برنمی‌انگیزند.\n"
            "مثال: [nIssues, info] = migrationlint('eval(x); clear all;')",
            (-1, 2), "ابزار توسعه"),
    }
