"""Phase 879: dead code elimination (deadcode).

deadcode(lines, outputs) runs backward liveness over simple
assignment lines: starting from the output variables, a line is
kept when it defines a live variable (its right-hand variables
become live) or when it may have a side effect (a non-assignment
statement, or an assignment whose right side calls a function).
Everything else is dead and reported by index.  This is the
classic mark-and-sweep a compiler does before code generation.
"""
import re

_IDENT = re.compile(r"[A-Za-z]\w*")
_ASSIGN = re.compile(r"^\s*([A-Za-z]\w*)\s*=(?!=)\s*(.+)$")
_KEYWORDS = {"if", "else", "elseif", "end", "for", "while",
             "function", "return", "true", "false"}


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def cell_texts(value, fname, what):
        if type(value).__name__ != "CellArray":
            raise EvalError(f"{fname}: {what} سلول رشته‌ای است")
        texts = []
        for row in value.data:
            for cell in row:
                text = H["text_of"](cell)
                if text is None:
                    raise EvalError(f"{fname}: هر خانهٔ {what} رشته است")
                texts.append(text)
        return texts

    def used_vars(expr):
        used = set()
        for match in _IDENT.finditer(expr):
            name = match.group(0)
            rest = expr[match.end():].lstrip()
            if rest.startswith("("):
                continue  # function name, not a variable
            if name not in _KEYWORDS:
                used.add(name)
        return used

    def has_call(expr):
        return any(expr[m.end():].lstrip().startswith("(")
                   for m in _IDENT.finditer(expr))

    def dead_code(it, a):
        if len(a) != 2:
            raise EvalError(
                "deadcode سطرها و خروجی‌ها می‌خواهد: "
                "[kept, info] = deadcode(lines, 'y')")
        lines = cell_texts(a[0], "deadcode", "سطرها")
        if not lines or len(lines) > 10000:
            raise EvalError(
                "deadcode: میان 1 و 10000 سطر لازم است")
        if H["text_of"](a[1]) is not None:
            outputs = [H["text_of"](a[1]).strip()]
        else:
            outputs = [t.strip() for t in
                       cell_texts(a[1], "deadcode", "خروجی‌ها")]
        if not outputs or any(
                not re.fullmatch(r"[A-Za-z]\w*", o)
                for o in outputs):
            raise EvalError(
                "deadcode: خروجی نام متغیر یا سلول نام‌هاست")
        live = set(outputs)
        keep = [False] * len(lines)
        for i in range(len(lines) - 1, -1, -1):
            line = lines[i].strip().rstrip(";").strip()
            if not line or line.startswith("%"):
                continue
            match = _ASSIGN.match(line)
            if match:
                target, rhs = match.group(1), match.group(2)
                if target in live or has_call(rhs):
                    keep[i] = True
                    live.discard(target)
                    live |= used_vars(rhs)
            else:
                keep[i] = True
                live |= used_vars(line)
        kept_lines = [lines[i] for i in range(len(lines)) if keep[i]]
        kept_idx = [i + 1 for i in range(len(lines)) if keep[i]]
        removed_idx = [i + 1 for i in range(len(lines))
                       if not keep[i]]
        fields = ["kept", "removed", "keptLines", "removedLines",
                  "liveVars", "total"]
        row = {
            "kept": num(len(kept_idx)),
            "removed": num(len(removed_idx)),
            "keptLines": np.array([kept_idx], dtype=float)
                         if kept_idx else np.zeros((1, 0)),
            "removedLines": np.array([removed_idx], dtype=float)
                            if removed_idx else np.zeros((1, 0)),
            "liveVars": CellArray([[v] for v in sorted(live)])
                        if live else CellArray([]),
            "total": num(len(lines)),
        }
        info = StructArray(fields, [[row]])
        kept = CellArray([[line] for line in kept_lines]) \
            if kept_lines else CellArray([])
        return multi_out(it, [kept, info])

    return {
        "deadcode": (
            dead_code,
            "[kept, info] = deadcode(lines, outputs)\n"
            "حذف کد مرده با زنده‌بودن وارونه: از متغیرهای خروجی "
            "آغاز می‌شود؛ سطری می‌ماند که متغیر زنده‌ای را تعریف "
            "کند (متغیرهای سمت راستش زنده می‌شوند) یا اثر جانبی "
            "داشته باشد (گزارهٔ غیرانتسابی یا انتساب با فراخوانی "
            "تابع). lines سلول سطرهای انتسابی و outputs نام یا "
            "سلول نام خروجی‌هاست. info شمار و شاخص سطرهای مانده و "
            "حذف‌شده را دارد.\n"
            "مثال: [kept, info] = deadcode({'a=2'; 'b=a+1'; "
            "'c=99'; 'y=b*2'}, 'y')",
            (2, 2), "سرعت و پروفایل"),
    }
