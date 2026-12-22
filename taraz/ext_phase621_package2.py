"""Phase 621: packages and namespaces, inspected.

packageList / packageMembers see both what is already loaded
(classes, functions, imports) and the +pkg folders on the search
path, so a package can be explored before anything in it runs.
qualifiedName / packageOf / importList / resolveName answer the
"what does this name mean here" questions explicitly.
"""
import os


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def cellstr(names):
        names = list(names)
        return CellArray([[n] for n in names]) if names \
            else CellArray([])

    def search_roots(it):
        roots = [os.getcwd()]
        for p in getattr(it, "_path", []):
            if p not in roots:
                roots.append(p)
        return roots

    def disk_packages(it):
        """{qualified package name: folder} from +folders on the
        path, subpackages included (depth-capped)."""
        found = {}

        def walk(folder, prefix, depth):
            if depth > 6:
                return
            try:
                entries = sorted(os.listdir(folder))
            except OSError:
                return
            for entry in entries:
                if not entry.startswith("+") or len(entry) < 2:
                    continue
                path = os.path.join(folder, entry)
                if not os.path.isdir(path):
                    continue
                qual = prefix + entry[1:]
                found.setdefault(qual, path)
                walk(path, qual + ".", depth + 1)

        for root in search_roots(it):
            walk(root, "", 0)
        return found

    def loaded_packages(it):
        pkgs = set()
        for qual in list(it.classes) + list(it.functions):
            if "." in qual:
                pkgs.add(qual.rsplit(".", 1)[0])
        for cls in it.classes.values():
            if cls.package:
                pkgs.add(cls.package)
        for target in it._imports.values():
            if "." in target:
                pkgs.add(target.rsplit(".", 1)[0])
        for wild in it._import_wildcards:
            pkgs.add(wild)
        # every ancestor package is a package too
        extra = set()
        for pkg in pkgs:
            parts = pkg.split(".")
            for i in range(1, len(parts)):
                extra.add(".".join(parts[:i]))
        return pkgs | extra

    def package_list(it, a):
        if a:
            raise EvalError("packageList ورودی نمی‌گیرد: c = packageList()")
        pkgs = loaded_packages(it) | set(disk_packages(it))
        return cellstr(sorted(pkgs))

    def file_kind(path):
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    s = line.strip()
                    if not s or s.startswith("%"):
                        continue
                    if s.startswith("classdef"):
                        return "class"
                    if s.startswith("function"):
                        return "function"
                    return "script"
        except OSError:
            pass
        return "function"

    def package_members(it, a):
        if len(a) != 1 or text_of(a[0]) is None:
            raise EvalError(
                "packageMembers یک نام بسته می‌خواهد: "
                "t = packageMembers('ie')")
        pkg = text_of(a[0]).strip()
        members = {}  # qualified -> (name, kind)
        folder = disk_packages(it).get(pkg)
        if folder is not None:
            try:
                entries = sorted(os.listdir(folder))
            except OSError:
                entries = []
            for entry in entries:
                path = os.path.join(folder, entry)
                if entry.startswith("+") and os.path.isdir(path):
                    qual = pkg + "." + entry[1:]
                    members[qual] = (entry[1:], "package")
                elif entry.endswith(".m") and os.path.isfile(path):
                    name = entry[:-2]
                    members[pkg + "." + name] = (name, file_kind(path))
        for qual in it.classes:
            if "." in qual and qual.rsplit(".", 1)[0] == pkg:
                members.setdefault(qual, (qual.rsplit(".", 1)[1],
                                          "class"))
        for qual in it.functions:
            if "." in qual and qual.rsplit(".", 1)[0] == pkg:
                members.setdefault(qual, (qual.rsplit(".", 1)[1],
                                          "function"))
        if not members and pkg not in loaded_packages(it) \
                and folder is None:
            raise EvalError(
                f"packageMembers: بستهٔ '{pkg}' نه بارگذاری شده نه "
                "پوشهٔ + آن در مسیر جست‌وجو هست")
        fields = ["Name", "Kind", "QualifiedName"]
        rows = [{"Name": name, "Kind": kind, "QualifiedName": qual}
                for qual, (name, kind) in sorted(members.items())]
        return StructArray(fields, [[r] for r in rows])

    def resolve_class(it, name):
        if name in it.classes:
            return it.classes[name]
        for cls in it.classes.values():
            if name in (cls.name, cls.qualified_name):
                return cls
        return None

    def qualified_name(it, a):
        if len(a) != 1:
            raise EvalError(
                "qualifiedName یک ورودی می‌خواهد: qualifiedName(x)")
        v = a[0]
        if type(v).__name__ == "ClassObject":
            return v.cls.qualified_name
        if type(v).__name__ == "FunctionHandle":
            if v.name is not None:
                return v.name
            if v.nested is not None:
                return v.nested.name
            raise EvalError(
                "qualifiedName: تابع بی‌نام نام کامل ندارد")
        name = text_of(v)
        if name is None:
            raise EvalError(
                "qualifiedName: شیء یا دستگیره یا نام می‌خواهد")
        cls = resolve_class(it, name)
        if cls is not None:
            return cls.qualified_name
        if name in it.functions:
            return name
        if name in it._imports:
            return it._imports[name]
        raise EvalError(
            f"qualifiedName: نام '{name}' به کلاس یا تابع بارگذاری‌شده "
            "حل نمی‌شود")

    def package_of(it, a):
        if len(a) != 1:
            raise EvalError("packageOf یک ورودی می‌خواهد: packageOf(x)")
        v = a[0]
        if type(v).__name__ == "ClassObject":
            return v.cls.package or ""
        if type(v).__name__ == "FunctionHandle":
            name = v.name or (v.nested.name if v.nested else None)
            if name is None:
                return ""
            return name.rsplit(".", 1)[0] if "." in name else ""
        name = text_of(v)
        if name is None:
            raise EvalError("packageOf: شیء یا دستگیره یا نام می‌خواهد")
        cls = resolve_class(it, name)
        if cls is not None:
            return cls.package or ""
        if name in it._imports:
            name = it._imports[name]
        if name in it.functions or name in it.classes:
            return name.rsplit(".", 1)[0] if "." in name else ""
        if "." in name:
            # a qualified spelling: the package part, loaded or not
            return name.rsplit(".", 1)[0]
        return ""

    def import_list(it, a):
        if a:
            raise EvalError(
                "importList ورودی نمی‌گیرد: [t, w] = importList()")
        if it._frames:
            imports = it._frames[-1].get("imports", {})
            wildcards = it._frames[-1].get("import_wildcards", [])
        else:
            imports = it._imports
            wildcards = it._import_wildcards
        fields = ["Name", "Target"]
        rows = [{"Name": name, "Target": target}
                for name, target in sorted(imports.items())]
        table = StructArray(fields, [[r] for r in rows])
        return H["multi_out"](it, [table, cellstr(wildcards)])

    def resolve_name(it, a):
        if len(a) != 1 or text_of(a[0]) is None:
            raise EvalError(
                "resolveName یک نام می‌خواهد: info = resolveName('sqrt')")
        name = text_of(a[0]).strip()
        kind = "unknown"
        qualified = ""
        if name in it.env:
            kind, qualified = "variable", name
        elif it._frames and name in it._frames[-1].get("nested", {}):
            kind, qualified = "nested-function", name
        elif name in it.classes:
            kind, qualified = "class", name
        elif resolve_class(it, name) is not None:
            cls = resolve_class(it, name)
            kind, qualified = "class", cls.qualified_name
        elif name in it.functions:
            kind, qualified = "function", name
        elif name in it._imports:
            qualified = it._imports[name]
            kind = "class" if qualified in it.classes else "function"
        elif name in disk_packages(it) or name in loaded_packages(it):
            kind, qualified = "package", name
        else:
            code = it.call_named("exist", [name, "builtin"], 1)
            if float(code.ravel()[0]) == 5:
                kind, qualified = "builtin", name
            else:
                where = it.call_named("which", [name], 1)
                if isinstance(where, str) and where \
                        and where != "built-in":
                    kind, qualified = "file", name
        fields = ["Name", "Kind", "QualifiedName", "Package"]
        row = {
            "Name": name,
            "Kind": kind,
            "QualifiedName": qualified,
            "Package": (qualified.rsplit(".", 1)[0]
                        if "." in qualified else ""),
        }
        return StructArray(fields, [[row]])

    demo = "import matlab.unittest.TestCase; "
    return {
        "packageList": (
            package_list,
            "c = packageList()\n"
            "بسته‌های شناخته‌شده در سلول ستونی: هم بارگذاری‌شده‌ها "
            "(کلاس و تابع و import) هم پوشه‌های +pkg در مسیر جست‌وجو، "
            "زیربسته‌ها هم در آن‌اند.\n"
            f"مثال: {demo}c = packageList()",
            (0, 1), "تابع"),
        "packageMembers": (
            package_members,
            "t = packageMembers('ie')\n"
            "عضوهای بسته در ساختار ستونی (Name و Kind و QualifiedName): "
            "تابع و کلاس و زیربسته، از پوشهٔ +pkg و از بارگذاری‌شده‌ها؛ "
            "پوشهٔ private عضو شمرده نمی‌شود.\n"
            f"مثال: {demo}t = packageMembers('matlab.unittest')",
            (1, 1), "تابع"),
        "qualifiedName": (
            qualified_name,
            "s = qualifiedName(x)\n"
            "نام کامل شیء یا دستگیره یا نام: برای کلاس بسته‌ای "
            "'pkg.Class' و برای نام importشده مقصد import.\n"
            f"مثال: {demo}s = qualifiedName('TestCase')",
            (1, 1), "تابع"),
        "packageOf": (
            package_of,
            "s = packageOf(x)\n"
            "بستهٔ شیء یا دستگیره یا نام؛ بی‌بسته رشتهٔ تهی است.\n"
            f"مثال: {demo}s = packageOf('TestCase')",
            (1, 1), "تابع"),
        "importList": (
            import_list,
            "[t, w] = importList()\n"
            "importهای فضای کاری جاری: t ساختار Name/Target و w سلول "
            "importهای ستاره‌ای (pkg.*)؛ درون تابع، importهای همان تابع.\n"
            f"مثال: {demo}[t, w] = importList()",
            (0, 2), "تابع"),
        "resolveName": (
            resolve_name,
            "info = resolveName('sqrt')\n"
            "نام در فضای کاری جاری به چه حل می‌شود: Kind یکی از "
            "variable و nested-function و class و function و builtin و "
            "package و file و unknown، با نام کامل و بسته‌اش. ترتیب "
            "سنجش: متغیر، تابع تو‌در‌تو، کلاس، تابع کاربر، import، "
            "بسته، builtin، فایل مسیر.\n"
            "مثال: info = resolveName('sqrt')",
            (1, 1), "تابع"),
    }
