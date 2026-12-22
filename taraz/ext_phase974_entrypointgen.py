"""Phase 974: console entry-point generator (entrypointgen).

Turns 'command=module:function' specs into the exact
entry_points.txt a wheel carries plus the matching
[project.scripts] pyproject snippet.  Commands, dotted module
paths and function names are validated as identifiers, duplicate
commands are rejected, and entries are sorted by command.
"""
import re

_COMMAND = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")
_MODULE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")
_FUNC = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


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
                        "entrypointgen: مشخصه‌ها متنی‌اند")
                out.append(t)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError("entrypointgen: مشخصه‌ها فهرست متنی‌اند")

    def entrypointgen(it, a):
        if len(a) != 1:
            raise EvalError(
                "entrypointgen یک ورودی می‌خواهد: "
                "[text, info] = entrypointgen(specs)")
        specs = texts(a[0])
        if not specs or len(specs) > 100:
            raise EvalError(
                "entrypointgen: میان یک تا صد مشخصه لازم است")
        entries = {}
        for spec in specs:
            if "=" not in spec or ":" not in spec:
                raise EvalError(
                    "entrypointgen: هر مشخصه به صورت "
                    f"command=module:function است: {spec}")
            command, target = spec.split("=", 1)
            module, func = target.rsplit(":", 1)
            command, module, func = (command.strip(),
                                     module.strip(), func.strip())
            if not _COMMAND.match(command):
                raise EvalError(
                    f"entrypointgen: نام فرمان نامعتبر: {command}")
            if not _MODULE.match(module):
                raise EvalError(
                    f"entrypointgen: مسیر ماژول نامعتبر: {module}")
            if not _FUNC.match(func):
                raise EvalError(
                    f"entrypointgen: نام تابع نامعتبر: {func}")
            if command in entries:
                raise EvalError(
                    f"entrypointgen: فرمان تکراری: {command}")
            entries[command] = (module, func)
        ordered = sorted(entries)
        text = "[console_scripts]\n" + "".join(
            f"{c} = {entries[c][0]}:{entries[c][1]}\n"
            for c in ordered)
        pyproject = "[project.scripts]\n" + "".join(
            f'{c} = "{entries[c][0]}:{entries[c][1]}"\n'
            for c in ordered)
        fields = ["pyproject", "nEntries", "commands", "modules"]
        row = {
            "pyproject": pyproject,
            "nEntries": num(len(ordered)),
            "commands": CellArray([[c] for c in ordered]),
            "modules": CellArray(
                [[entries[c][0]] for c in ordered]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [text, info])

    return {
        "entrypointgen": (
            entrypointgen,
            "[text, info] = entrypointgen(specs)\n"
            "مشخصه‌های command=module:function را به متن دقیق "
            "entry_points.txt که wheel حمل می‌کند و برش همتای "
            "[project.scripts] در pyproject بدل می‌کند. نام فرمان "
            "و مسیر نقطه‌ای ماژول و نام تابع شناسه‌وار اعتبارسنجی "
            "و فرمان تکراری رد می‌شود و ورودی‌ها بر نام فرمان "
            "مرتب می‌شوند.\n"
            "مثال: [text, info] = entrypointgen({'taraz=mr:console_main'})",
            (-1, 2), "ابزار توسعه"),
    }
