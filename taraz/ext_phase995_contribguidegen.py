"""Phase 995: contributing guide generator (contribguidegen).

Builds a CONTRIBUTING document with fixed sections (setup,
workflow, tests, style, commits, pull-request checklist) around
the project's own name, test command and optional style guide.
Commands are fenced verbatim, so backticks and newlines in them
are refused rather than escaped into a broken document.
"""
import re

_SECTIONS = ["راه‌اندازی", "گردش کار", "تست‌ها", "سبک کد",
             "پیام‌های کامیت", "چک‌لیست درخواست ادغام"]
_CHECKLIST = [
    "همهٔ تست‌ها سبزند",
    "برای رفتار تازه تست نوشته شده است",
    "مستندات و مثال‌های راهنما به‌روزند",
    "هیچ راز یا کلیدی در کد نیست",
    "تغییر شکننده در یادداشت انتشار آمده است",
    "نام و امضای مثال هر تابع تازه اجراشده است",
]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def clean(value, label, allow_space=True):
        text = H["text_of"](value)
        if text is None or not text.strip():
            raise EvalError(
                f"contribguidegen: {label} رشتهٔ ناتهی است")
        text = text.strip()
        if "\n" in text or "`" in text or \
                (not allow_space and " " in text):
            raise EvalError(
                f"contribguidegen: {label} خط تازه و بک‌تیک ندارد")
        return text

    def contribguidegen(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "contribguidegen دو یا سه ورودی می‌خواهد: "
                "[md, info] = contribguidegen(project, testCommand, "
                "styleGuide)")
        project = clean(a[0], "نام پروژه")
        if len(project) > 80 or re.search(r"[#<>]", project):
            raise EvalError(
                "contribguidegen: نام پروژه کوتاه و بی‌نشانهٔ "
                "قالب‌بندی است")
        test_command = clean(a[1], "فرمان تست")
        style = "PEP 8"
        if len(a) == 3:
            style = clean(a[2], "راهنمای سبک")
        out = [
            f"# مشارکت در {project}", "",
            "پیش از هر تغییری، این سند را کامل بخوانید.", "",
            f"## {_SECTIONS[0]}", "",
            "مخزن را کلون کنید و وابستگی‌ها را در محیط مجازی "
            "نصب کنید؛ هیچ کلید یا رازی را در مخزن نگذارید.", "",
            f"## {_SECTIONS[1]}", "",
            "1. برای هر کار یک شاخهٔ جدا بسازید.",
            "2. تغییر را کوچک و تک‌منظوره نگه دارید.",
            "3. پیش از درخواست ادغام، تست‌ها را اجرا کنید.", "",
            f"## {_SECTIONS[2]}", "",
            "```bash", test_command, "```", "",
            "تستی که اجرا نشده، سبز شمرده نمی‌شود.", "",
            f"## {_SECTIONS[3]}", "",
            f"سبک کد پیرو {style} است؛ نام‌ها روشن و خطاها "
            "با پیام دقیق باشند.", "",
            f"## {_SECTIONS[4]}", "",
            "پیام کامیت کوتاه و امری است و چرایی تغییر را "
            "می‌گوید، نه فقط چگونگی آن را.", "",
            f"## {_SECTIONS[5]}", "",
        ]
        out += [f"- [ ] {item}" for item in _CHECKLIST]
        md = "\n".join(out) + "\n"
        fields = ["project", "testCommand", "styleGuide",
                  "nSections", "nChecklist", "wordCount",
                  "sections"]
        row = {
            "project": project, "testCommand": test_command,
            "styleGuide": style,
            "nSections": num(len(_SECTIONS)),
            "nChecklist": num(len(_CHECKLIST)),
            "wordCount": num(len(md.split())),
            "sections": CellArray([[s] for s in _SECTIONS]),
        }
        return multi_out(it, [md, StructArray(fields, [[row]])])

    return {
        "contribguidegen": (
            contribguidegen,
            "[md, info] = contribguidegen(project, testCommand, styleGuide)\n"
            "راهنمای مشارکت را با شش بخش ثابت (راه‌اندازی، گردش "
            "کار، تست‌ها، سبک کد، پیام‌های کامیت و چک‌لیست "
            "درخواست ادغام با شش مورد) پیرامون نام پروژه و فرمان "
            "تست خودش می‌سازد؛ فرمان عیناً در بلوک کد می‌نشیند و "
            "خط تازه یا بک‌تیک در آن رد می‌شود تا سند نشکند. "
            "راهنمای سبک پیش‌فرض PEP 8 است.\n"
            "مثال: [md, info] = contribguidegen('Taraz', 'python3 -m pytest -q')",
            (-1, 2), "ابزار توسعه"),
    }
