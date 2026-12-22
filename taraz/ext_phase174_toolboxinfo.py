"""Phase 174: toolboxinfo -- toolbox catalogue and versions.

The catalogue lists the toolboxes this build actually ships, with
their headline functions. Every listed name is a real builtin of
this interpreter (core or an ext_phase module); the version is the
interpreter version from H, never invented per-toolbox numbers.
"""

_TOOLBOXES = [
    ("core", "هستهٔ زبان و ماتریس",
     ["zeros", "ones", "eye", "size", "sum", "mean", "inv", "det",
      "eig", "svd", "sort", "find", "disp", "sprintf"]),
    ("signal", "پردازش سیگنال و موجک",
     ["fft", "ifft", "conv", "filter", "fir1", "butter", "freqz",
      "pwelch", "dwt", "idwt", "wavedec", "waverec"]),
    ("image", "پردازش تصویر",
     ["imread", "imwrite", "imfilter", "imresize", "imrotate",
      "fspecial", "imgradient", "otsuthresh"]),
    ("control", "سامانهٔ خطی و کنترل",
     ["tf", "bode", "nyquist", "margin", "stepinfo", "lsim",
      "impulse"]),
    ("sparse", "جبر خطی تنک",
     ["sparse", "issparse", "full", "spdiags", "pcg", "gmres",
      "bicgstab", "spsolve", "ilu"]),
    ("stats", "آمار و احتمال",
     ["rand", "randn", "normpdf", "normcdf", "ttest", "anova1",
      "regress", "kmeans", "pca", "std", "var", "median"]),
    ("io", "فایل، وب و XML",
     ["readmatrix", "writematrix", "jsonencode", "jsondecode",
      "xmlread", "xmlwrite", "xml2struct", "struct2xml",
      "webread", "webwrite", "timer"]),
    ("ie", "جعبه‌ابزار مهندسی صنایع",
     ["eoq", "rop", "epq", "mm1", "mmc", "linprog", "cpm",
      "pert", "mrp", "dijkstra", "tsp", "fmea", "dea"]),
    ("optim", "بهینه‌سازی و حساب عددی",
     ["fzero", "fsolve", "fminsearch", "fmincon", "quadprog",
      "ode45", "integral", "interp1", "polyfit"]),
]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    text_of = H["text_of"]
    version = H["version"]

    def entry(name, title, functions):
        return {"Name": name, "Title": title,
                "Version": version,
                "FunctionCount": np.array([[float(len(functions))]]),
                "Functions": CellArray([list(functions)])}

    def toolboxinfo(it, a):
        if len(a) == 0:
            fields = ["Name", "Title", "Version", "FunctionCount",
                      "Functions"]
            return StructArray(
                fields,
                [[entry(n, t, f)] for n, t, f in _TOOLBOXES])
        if len(a) == 1 and text_of(a[0]) is not None:
            want = text_of(a[0]).strip().lower()
            for n, t, f in _TOOLBOXES:
                if want in (n, t.lower()):
                    return StructArray(
                        ["Name", "Title", "Version",
                         "FunctionCount", "Functions"],
                        [[entry(n, t, f)]])
            raise EvalError(
                f"toolboxinfo: جعبه‌ابزار '{text_of(a[0])}' نیست؛ "
                "نام‌ها: " + "، ".join(n for n, _t, _f in _TOOLBOXES))
        raise EvalError(
            "toolboxinfo بی‌ورودی یا با نام جعبه‌ابزار است: "
            "s = toolboxinfo() یا toolboxinfo('signal')")

    return {
        "toolboxinfo": (toolboxinfo,
                        "s = toolboxinfo()  یا  s = toolboxinfo('signal')\n"
                        "فهرست جعبه‌ابزارهای این ساخت را با نام، عنوان فارسی، نسخهٔ مفسر، شمار تابع و فهرست تابع‌های شاخص هر یک برمی‌گرداند؛ با نام، فقط همان یک جعبه‌ابزار.\n"
                        "مثال: s = toolboxinfo('control')",
                        (-1, 1), "تابع"),
    }
