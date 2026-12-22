"""Phase 956: English function reference generator (enreference).

Builds a complete English Markdown reference from BUILTIN_HELP:
English scaffolding, table of contents by category, and for every
function an English summary sentence, its call signature and its
worked example; the original Persian description is preserved in a
labelled block so nothing is lost.  FUNCTIONS-en.md is generated
from this builtin's output.
"""

_CATEGORY_EN = {
    "ماتریس و عدد": "Matrices and numbers",
    "آرایهٔ چندبعدی": "Multidimensional arrays",
    "رشته و چاپ": "Strings and printing",
    "رده‌ای categorical": "Categorical arrays",
    "جدول": "Tables",
    "تاریخ و زمان": "Dates and time",
    "منطقی و ماسک": "Logical operations",
    "مجموعه": "Sets",
    "مرتب‌سازی و جست‌وجو": "Sorting and searching",
    "جبر خطی": "Linear algebra",
    "درون‌یابی و برازش": "Interpolation and fitting",
    "حساب عددی": "Numerical calculus",
    "سیگنال و FFT": "Signals and FFT",
    "پردازش تصویر": "Image processing",
    "آمار و احتمال": "Statistics and probability",
    "سلول‌آرایه": "Cell arrays",
    "ساختار": "Structures",
    "کلاس و شیء": "Classes and objects",
    "تابع": "Functions",
    "خطا و هشدار": "Errors and warnings",
    "جعبه‌ابزار مهندسی صنایع": "Industrial engineering toolbox",
    "نمودار متنی": "Text plotting",
    "رابط کاربری متنی": "Text user interface",
    "فایل و زمان": "Files and time",
    "سرعت و پروفایل": "Speed and profiling",
    "فضای کاری و اشکال‌زدایی": "Workspace and debugging",
    "تست واحد": "Unit testing",
    "سامانهٔ خطی و کنترل": "Linear systems and control",
    "کنترل و سیستم": "Control systems",
    "هندسهٔ محاسباتی": "Computational geometry",
    "مالی و اقتصادسنجی": "Finance and econometrics",
    "پردازش سیگنال و تصویر": "Signal and image processing",
    "گراف و بهینه‌سازی": "Graphs and optimization",
    "متن و رشته": "Text and strings",
    "ابزار توسعه": "Developer tools",
    "یادگیری ماشین": "Machine learning",
    "یادگیری عمیق": "Deep learning",
    "رباتیک": "Robotics",
    "انرژی و محیط‌زیست": "Energy and environment",
    "سلامت و اپیدمیولوژی": "Health and epidemiology",
    "ورزش و بازی": "Sports and games",
    "gpuArray و برگشت CPU": "gpuArray and CPU transfer",
    "tall و datastore": "Tall arrays and datastores",
    "نگاشت containers.Map و dictionary":
        "containers.Map and dictionary",
    "زمان و مکان": "Time and place",
    "کنترل کیفیت آماری": "Statistical quality control",
    "پردازش سیگنال": "Signal processing",
    "گرافیک و نمودار داده‌ای": "Graphics and data charts",
    "رمزنگاری و امنیت داده": "Cryptography and data security",
    "علوم زمین و محیط زیست": "Earth and environmental science",
    "بینایی و صوت": "Vision and audio",
    "دادهٔ بزرگ و سامانه": "Big data and systems",
    "کوانتوم و کدگذاری": "Quantum and coding",
    "آزمون و راستی‌آزمایی": "Testing and verification",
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

    def texts(value, name):
        text = H["text_of"](value)
        if text is not None:
            return [text]
        if isinstance(value, CellArray):
            out = []
            for item in value.flat_column_major():
                item_text = H["text_of"](item)
                if item_text is None:
                    raise EvalError(
                        f"enreference: {name} فهرست نام‌های متنی است")
                out.append(item_text)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError(f"enreference: {name} نام یا فهرست نام است")

    def split_help(help_text):
        lines = [ln.rstrip() for ln in str(help_text).split("\n")]
        signature = lines[0].strip() if lines else ""
        example = ""
        description = []
        for line in lines[1:]:
            if line.strip().startswith("مثال:"):
                example = line.strip()[len("مثال:"):].strip()
            elif line.strip():
                description.append(line.strip())
        return signature, " ".join(description), example

    def enreference(it, a):
        if len(a) > 1:
            raise EvalError(
                "enreference حداکثر یک ورودی می‌خواهد: "
                "[md, info] = enreference({'zeros', 'ones'})")
        import mr
        help_map = mr.BUILTIN_HELP
        categories = list(getattr(mr, "_HELP_CATEGORIES", []))
        category_of = {}
        for title, names in categories:
            for fn_name in names:
                category_of.setdefault(fn_name, title)
        if a:
            wanted = texts(a[0], "names")
            if not wanted:
                raise EvalError("enreference: فهرست نام‌ها تهی است")
            unknown = [n for n in wanted if n not in help_map]
            if unknown:
                raise EvalError(
                    "enreference: تابع ناشناخته: "
                    + ", ".join(unknown[:5]))
            # De-duplicate, preserving the requested order.
            seen = set()
            ordered = []
            for n in wanted:
                if n not in seen:
                    seen.add(n)
                    ordered.append(n)
            grouped = [("Selected functions", ordered)]
        else:
            grouped = []
            placed = set()
            for title, names in categories:
                members = [n for n in names
                           if n in help_map and n not in placed]
                if members:
                    grouped.append(
                        (_CATEGORY_EN.get(title, title), members))
                    placed.update(members)
            rest = sorted(n for n in help_map if n not in placed)
            if rest:
                grouped.append(("Other functions", rest))
            ordered = [n for _, members in grouped for n in members]

        out = []
        out.append("# Taraz Function Reference (English)")
        out.append("")
        out.append(
            "Taraz is a MATLAB successor for industrial engineering. "
            "This reference is generated from the built-in help "
            f"registry (Taraz {H['version']}); it lists "
            f"{len(ordered)} functions. Signatures and examples are "
            "shown exactly as the interpreter accepts them, and the "
            "original Persian description of each function is kept "
            "in a labelled block.")
        out.append("")
        out.append("## Contents")
        out.append("")
        for title, members in grouped:
            out.append(f"- **{title}** ({len(members)}): "
                       + ", ".join(f"`{n}`" for n in members))
        out.append("")
        n_example = 0
        for title, members in grouped:
            out.append(f"## {title}")
            out.append("")
            for name in members:
                signature, description, example = split_help(
                    help_map[name])
                if example:
                    n_example += 1
                out.append(f"### `{name}`")
                out.append("")
                summary = (f"`{name}` belongs to the {title} group. "
                           "Its call form is shown below"
                           + (" together with a worked, "
                              "self-contained example."
                              if example else "."))
                out.append(summary)
                out.append("")
                out.append("```matlab")
                out.append(signature)
                out.append("```")
                out.append("")
                if example:
                    out.append("Example:")
                    out.append("")
                    out.append("```matlab")
                    out.append(example)
                    out.append("```")
                    out.append("")
                if description:
                    out.append("Persian description (original help):")
                    out.append("")
                    out.append("> " + description)
                    out.append("")
        md = "\n".join(out).rstrip() + "\n"
        fields = ["nFunctions", "nCategories", "nWithExample",
                  "bytes", "version"]
        row = {
            "nFunctions": num(len(ordered)),
            "nCategories": num(len(grouped)),
            "nWithExample": num(n_example),
            "bytes": num(len(md.encode("utf-8"))),
            "version": str(H["version"]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [md, info])

    return {
        "enreference": (
            enreference,
            "[md, info] = enreference(names)\n"
            "مرجع انگلیسی توابع را به صورت Markdown از BUILTIN_HELP "
            "می‌سازد: فهرست مطالب رده‌بندی‌شده، برای هر تابع جملهٔ "
            "خلاصهٔ انگلیسی، امضای فراخوانی و مثال اجراشدنی، و متن "
            "توضیح فارسی اصلی در بلوک برچسب‌خورده تا چیزی گم نشود. "
            "بی‌ورودی همهٔ توابع را می‌آورد؛ با نام یا فهرست نام‌ها "
            "همان زیرمجموعه را. فایل FUNCTIONS-en.md خروجی همین "
            "تابع است.\n"
            "مثال: [md, info] = enreference({'zeros', 'ones'})",
            (-1, 2), "ابزار توسعه"),
    }
