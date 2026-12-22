"""Phase 957: MATLAB script compatibility check (matlabcompat).

Static scan of MATLAB source text: every called name is classified
as a Taraz builtin, a function defined in the script itself, or
unknown; constructs Taraz does not support (classdef, parfor, spmd,
symbolic toolbox entry points, COM/Java/Python bridges, Simulink)
are flagged.  Comments and string literals are blanked first so
they never produce phantom calls.  The score is the percentage of
known calls minus ten points per unsupported construct kind.
"""
import re

_UNSUPPORTED = [
    ("classdef", r"\bclassdef\b"),
    ("parfor", r"\bparfor\b"),
    ("spmd", r"\bspmd\b"),
    ("syms", r"\b(syms|sym|vpa)\s*\("),
    ("simulink", r"\b(sim|open_system|load_system)\s*\("),
    ("actxserver", r"\bactxserver\s*\("),
    ("NET", r"\bNET\."),
    ("java", r"\bjava\."),
    ("py", r"\bpy\."),
    ("matlab.engine", r"\bmatlab\.engine\b"),
    ("coder", r"\bcoder\."),
    ("appdesigner", r"\bappdesigner\b"),
    ("parfeval", r"\b(parfeval|parpool|batch)\s*\("),
]
_KEYWORDS = {"if", "elseif", "for", "while", "switch", "catch",
             "function", "return", "parfor", "spmd", "arguments"}


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def blank_noise(code):
        # Blank %{ %} block comments, % line comments and string
        # literals, preserving line structure and length.
        code = re.sub(r"%\{.*?%\}",
                      lambda m: re.sub(r"[^\n]", " ", m.group(0)),
                      code, flags=re.S)
        out_lines = []
        for line in code.split("\n"):
            line = re.sub(r"'(?:[^']|'')*'", "''", line)
            line = re.sub(r'"(?:[^"]|"")*"', '""', line)
            pos = line.find("%")
            if pos >= 0:
                line = line[:pos]
            out_lines.append(line)
        return "\n".join(out_lines)

    def matlabcompat(it, a):
        if len(a) != 1 or H["text_of"](a[0]) is None:
            raise EvalError(
                "matlabcompat یک ورودی متنی می‌خواهد: "
                "[score, info] = matlabcompat(code)")
        code = H["text_of"](a[0])
        if not code.strip():
            raise EvalError("matlabcompat: کد تهی است")
        if len(code) > 2000000:
            raise EvalError("matlabcompat: کد بیش از اندازه بزرگ است")
        import mr
        clean = blank_noise(code)
        defined = set()
        for m in re.finditer(
                r"(?m)^\s*function\s+(?:\[[^\]]*\]|\w+)\s*=\s*"
                r"([A-Za-z]\w*)\s*\(", clean):
            defined.add(m.group(1))
        for m in re.finditer(
                r"(?m)^\s*function\s+([A-Za-z]\w*)\s*\(", clean):
            defined.add(m.group(1))
        calls = []
        for m in re.finditer(r"\b([A-Za-z]\w*)\s*\(", clean):
            name = m.group(1)
            if name in _KEYWORDS:
                continue
            # A definition line names the function; it is not a call.
            line_start = clean.rfind("\n", 0, m.start()) + 1
            if re.match(r"\s*function\b",
                        clean[line_start:m.start() + len(name)]):
                continue
            calls.append(name)
        known = [c for c in calls
                 if c in mr.BUILTINS or c in defined]
        unknown = sorted({c for c in calls
                          if c not in mr.BUILTINS
                          and c not in defined})
        unsupported = [label for label, pattern in _UNSUPPORTED
                       if re.search(pattern, clean)]
        n_calls = len(calls)
        ratio = (len(known) / n_calls) if n_calls else 1.0
        score = max(0.0, 100.0 * ratio - 10.0 * len(unsupported))
        fields = ["nCalls", "nKnown", "nUnknown", "unknown",
                  "unsupported", "definedFunctions", "compatible",
                  "nLines"]
        row = {
            "nCalls": num(n_calls),
            "nKnown": num(len(known)),
            "nUnknown": num(len(unknown)),
            "unknown": CellArray([[u] for u in unknown]),
            "unsupported": CellArray([[u] for u in unsupported]),
            "definedFunctions": CellArray(
                [[d] for d in sorted(defined)]),
            "compatible": num(1 if not unknown
                              and not unsupported else 0),
            "nLines": num(code.count("\n") + 1),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(score), info])

    return {
        "matlabcompat": (
            matlabcompat,
            "[score, info] = matlabcompat(code)\n"
            "سازگاری اسکریپت متلب با تراز را ایستا وارسی می‌کند: "
            "هر فراخوانی یا تابع داخلی تراز است، یا تابعی که خود "
            "اسکریپت تعریف کرده، یا ناشناخته؛ سازه‌های پشتیبانی‌نشده "
            "مانند classdef و parfor و syms و پل‌های COM و Java و "
            "Python و Simulink نیز پرچم می‌خورند. توضیح‌ها و رشته‌ها "
            "پیش از اسکن خنثی می‌شوند تا فراخوانی خیالی نسازند. "
            "امتیاز درصد فراخوانی‌های شناخته‌شده منهای ده نمره به "
            "ازای هر گونه سازهٔ پشتیبانی‌نشده است.\n"
            "مثال: [score, info] = matlabcompat('x = zeros(3); y = mean(x);')",
            (-1, 2), "ابزار توسعه"),
    }
