"""Phase 978: clean uninstall planner (uninstallplan).

Given installed RECORD lines ('path,sha256=...,size') or plain
paths, decides what a clean uninstall may remove and what it
must keep: package files, dist-info and __pycache__ are removed
(deepest first); user config/data, paths escaping the prefix
('..' or absolute) and shared files are kept with a stated
reason.  Reports bytes freed and the pip command.
"""
import re

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_KEEP_MARKERS = ("/.config/", "config/", "data/", ".tarazrc",
                 "user-data/")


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
                        "uninstallplan: خط‌ها متنی‌اند")
                out.append(t)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError("uninstallplan: خط‌ها فهرست متنی‌اند")

    def uninstallplan(it, a):
        if len(a) != 2:
            raise EvalError(
                "uninstallplan دو ورودی می‌خواهد: "
                "[plan, info] = uninstallplan(name, record)")
        name = H["text_of"](a[0])
        if name is None or not _NAME.match(name.strip()):
            raise EvalError("uninstallplan: نام بسته نامعتبر است")
        name = name.strip()
        lines = texts(a[1])
        if not lines or len(lines) > 10000:
            raise EvalError(
                "uninstallplan: میان یک تا ده‌هزار خط لازم است")
        remove = []   # (path, size)
        keep = []     # "path (reason)"
        seen = set()
        for line in lines:
            parts = line.rsplit(",", 2)
            path, size = line.strip(), 0
            if len(parts) == 3 and (parts[1].startswith("sha256=")
                                    or parts[1] == ""):
                path = parts[0].strip()
                if parts[2].strip().isdigit():
                    size = int(parts[2].strip())
            if not path:
                raise EvalError("uninstallplan: مسیر تهی است")
            if path in seen:
                continue
            seen.add(path)
            norm = path.replace("\\", "/")
            if norm.startswith("/") or ".." in norm.split("/"):
                keep.append(f"{path} (outside prefix)")
            elif any(m in f"/{norm}" for m in _KEEP_MARKERS):
                keep.append(f"{path} (user data)")
            elif norm.startswith("shared/") \
                    or "/shared/" in norm:
                keep.append(f"{path} (shared)")
            else:
                remove.append((path, size))
        # Deepest first so directories empty out before removal.
        remove.sort(key=lambda ps: (-ps[0].count("/"), ps[0]))
        keep.sort()
        freed = sum(size for _, size in remove)
        command = f"pip uninstall -y {name}"
        plan_lines = [f"# Clean uninstall plan for {name}",
                      command]
        plan_lines += [f"remove {p}" for p, _ in remove]
        plan_lines += [f"keep {k}" for k in keep]
        plan = "\n".join(plan_lines) + "\n"
        fields = ["command", "nRemove", "nKeep", "bytesFreed",
                  "remove", "keep"]
        row = {
            "command": command,
            "nRemove": num(len(remove)),
            "nKeep": num(len(keep)),
            "bytesFreed": num(freed),
            "remove": CellArray([[p] for p, _ in remove]),
            "keep": CellArray([[k] for k in keep]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [plan, info])

    return {
        "uninstallplan": (
            uninstallplan,
            "[plan, info] = uninstallplan(name, record)\n"
            "برنامهٔ حذف نصب تمیز را از خط‌های RECORD نصب‌شده "
            "(path,sha256=...,size) یا مسیر ساده می‌سازد: فایل‌های "
            "بسته و dist-info و __pycache__ ژرف‌ترین‌نخست حذف "
            "می‌شوند و پیکربندی و دادهٔ کاربر و مسیرهای بیرون از "
            "پیشوند و فایل‌های مشترک با دلیل گفته‌شده نگه داشته "
            "می‌شوند. بایت‌های آزادشده و فرمان pip گزارش "
            "می‌شود.\n"
            "مثال: [plan, info] = uninstallplan('taraz', {'taraz/mr.py,sha256=abc,100', 'config/taraz.toml,sha256=def,20'})",
            (-1, 2), "ابزار توسعه"),
    }
