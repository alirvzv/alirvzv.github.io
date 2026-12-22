"""Phase 964: error message catalogue (errcatalog).

A curated catalogue of the twelve error families a Taraz/MATLAB
user actually meets, each with its MATLAB identifier, Persian
cause and Persian remedy.  Lookup by key, by MATLAB identifier, or
by substring; no argument lists the whole catalogue.
"""

_CATALOG = [
    ("index", "MATLAB:badsubscript", "اندیس بیرون از محدوده",
     "اندیس از اندازهٔ آرایه بزرگ‌تر است یا صفر و منفی است؛ "
     "اندیس‌گذاری در متلب و تراز از یک آغاز می‌شود.",
     "اندازه را با size ببین و اندیس را در بازهٔ 1 تا numel نگه دار."),
    ("dimension", "MATLAB:dimagree", "ناهماهنگی ابعاد",
     "ابعاد دو عملوند برای عملگر ماتریسی نمی‌خواند.",
     "برای عمل عنصری .* و ./ به کار ببر یا با transpose و reshape ابعاد را هماهنگ کن."),
    ("undefined", "MATLAB:UndefinedFunction", "تابع یا متغیر ناشناخته",
     "نام فراخوانده‌شده نه متغیر فضای کاری است و نه تابع شناخته‌شده.",
     "املای نام را وارسی کن؛ با fuzzyhelp نزدیک‌ترین نام را بیاب."),
    ("arity", "MATLAB:TooManyInputs", "شمار ورودی یا خروجی نادرست",
     "تابع با شمار ورودی یا خروجی‌ای صدا زده شده که نمی‌پذیرد.",
     "امضای تابع را در راهنما ببین و فراخوانی را با آن هماهنگ کن."),
    ("type", "MATLAB:invalidType", "گونهٔ دادهٔ نادرست",
     "ورودی از گونه‌ای است که تابع نمی‌پذیرد، مانند متن به جای عدد.",
     "گونه را با class ببین و با double یا str2double بدلش کن."),
    ("syntax", "MATLAB:SyntaxError", "خطای نگارشی",
     "کد از نظر دستوری خوانا نیست؛ پرانتز یا end جا افتاده است.",
     "خط گزارش‌شده و خط پیش از آن را ببین؛ توازن پرانتز و end را بشمار."),
    ("file", "MATLAB:FileNotFound", "فایل پیدا نشد",
     "مسیر داده‌شده وجود ندارد یا در مسیر جست‌وجو نیست.",
     "با exist و pwd مسیر را وارسی کن و مسیر کامل بده."),
    ("singular", "MATLAB:singularMatrix", "ماتریس تکین",
     "ماتریس وارون ندارد یا به تکینی نزدیک است و حل دستگاه ناپایدار می‌شود.",
     "رتبه را با rank و شرط را با cond ببین؛ pinv یا تنظیم تیخونوف به کار ببر."),
    ("convergence", "MATLAB:NoConvergence", "هم‌گرا نشدن حل‌گر",
     "حل‌گر عددی در سقف تکرار به دقت خواسته‌شده نرسیده است.",
     "حدس آغازین بهتر، مقیاس‌بندی متغیرها یا تلورانس واقع‌بینانه‌تر بده."),
    ("permission", "MATLAB:PermissionDenied", "دسترسی رد شد",
     "سامانهٔ عامل اجازهٔ خواندن یا نوشتن مسیر را نمی‌دهد.",
     "مجوزهای مسیر را وارسی کن یا در پوشه‌ای نوشتنی بنویس."),
    ("memory", "MATLAB:nomem", "کمبود حافظه",
     "آرایهٔ خواسته‌شده از حافظهٔ در دسترس بزرگ‌تر است.",
     "داده را تکه‌تکه پردازش کن و از sparse برای ماتریس خلوت بهره بگیر."),
    ("encoding", "MATLAB:EncodingError", "خطای کدگذاری متن",
     "بایت‌های فایل با کدگذاری فرض‌شده خوانا نیستند.",
     "فایل را با UTF-8 باز کن و کدگذاری را صریح اعلام کن."),
]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def errcatalog(it, a):
        if len(a) > 1:
            raise EvalError(
                "errcatalog حداکثر یک ورودی می‌خواهد: "
                "[text, info] = errcatalog('index')")
        if not a:
            matched = list(_CATALOG)
        else:
            query = H["text_of"](a[0])
            if query is None or not query.strip():
                raise EvalError("errcatalog: پرسمان متنی ناتهی است")
            q = query.strip().lower()
            matched = [e for e in _CATALOG
                       if q == e[0] or q == e[1].lower()
                       or q in e[0] or q in e[1].lower()
                       or q in e[2]]
            if not matched:
                raise EvalError(
                    "errcatalog: مدخلی با این پرسمان نیست؛ "
                    "کلیدها: " + ", ".join(e[0] for e in _CATALOG))
        blocks = []
        for key, matlab_id, title, cause, remedy in matched:
            blocks.append(
                f"[{key}] {title} ({matlab_id})\n"
                f"علت: {cause}\nدرمان: {remedy}")
        text = "\n\n".join(blocks) + "\n"
        fields = ["keys", "nMatches", "nCatalog"]
        row = {
            "keys": CellArray([[e[0]] for e in matched]),
            "nMatches": num(len(matched)),
            "nCatalog": num(len(_CATALOG)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [text, info])

    return {
        "errcatalog": (
            errcatalog,
            "[text, info] = errcatalog(query)\n"
            "فهرست دوازده خانوادهٔ خطایی است که کاربر تراز و متلب "
            "واقعاً می‌بیند: اندیس، ابعاد، ناشناخته، شمار ورودی، "
            "گونه، نگارش، فایل، تکینی، هم‌گرایی، دسترسی، حافظه و "
            "کدگذاری؛ هر یک با شناسهٔ متلب، علت فارسی و درمان "
            "فارسی. جست‌وجو با کلید یا شناسهٔ متلب یا زیررشته است "
            "و بی‌ورودی کل فهرست می‌آید.\n"
            "مثال: [text, info] = errcatalog('index')",
            (-1, 2), "ابزار توسعه"),
    }
