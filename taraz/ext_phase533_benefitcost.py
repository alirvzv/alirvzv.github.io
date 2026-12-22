"""Phase 533: benefit-cost ratio, single and incremental (benefitcost).

Benefits and costs are non-negative flows at t = 0..n-1; rows are
alternatives when matrices are given.  Besides each BCR and net PV,
the incremental BCR of stepping from each alternative to the next
costlier one is reported (the correct way to choose among mutually
exclusive projects), together with the max-net-PV recommendation.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def scalar(v, name):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) \
                or arr.size != 1:
            raise EvalError(f"benefitcost: {name} باید اسکالر عددی "
                            "حقیقی باشد")
        x = float(np.asarray(arr, dtype=float).ravel()[0])
        if not np.isfinite(x):
            raise EvalError(f"benefitcost: {name} نباید نامتناهی باشد")
        return x

    def mat(v, name):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError(f"benefitcost: {name} باید ماتریس عددی "
                            "حقیقی باشد")
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or arr.size == 0:
            raise EvalError(f"benefitcost: {name} باید ماتریس ناتهی "
                            "باشد؛ هر سطر یک گزینه و هر ستون یک دوره")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"benefitcost: {name} نباید نامتناهی باشد")
        if np.any(arr < 0):
            raise EvalError(f"benefitcost: {name} نامنفی است؛ هزینه و "
                            "منفعت جدا داده می‌شوند، نه خالص")
        return arr

    def benefitcost(it, a):
        if len(a) < 3 or len(a) % 2 == 0:
            raise EvalError(
                "benefitcost سه ورودی و گزینه‌های نام-مقدار می‌خواهد: "
                "[bcr, info] = benefitcost(rate, benefits, costs, "
                "'Salvage', s)")
        rate = scalar(a[0], "rate (نرخ تنزیل)")
        benefits = mat(a[1], "benefits (منفعت‌های هر دوره)")
        costs = mat(a[2], "costs (هزینه‌های هر دوره)")
        if rate <= -1:
            raise EvalError("benefitcost: نرخ تنزیل rate باید بزرگ‌تر "
                            "از ‎-1‎ باشد")
        if benefits.shape != costs.shape:
            raise EvalError("benefitcost: benefits و costs باید هم‌اندازه "
                            "باشند؛ هر سطر یک گزینه و هر ستون یک دوره")
        opts = name_value("benefitcost", a[3:], ["Salvage"])
        m, n = benefits.shape
        salvage = np.zeros(m)
        if "Salvage" in opts:
            s = as_array(opts["Salvage"])
            if not isinstance(s, np.ndarray) or np.iscomplexobj(s):
                raise EvalError("benefitcost: Salvage (ارزش اسقاط پایان "
                                "عمر) باید عددی باشد")
            s = np.asarray(s, dtype=float).ravel()
            if s.size == 1:
                salvage[:] = s[0]
            elif s.size == m:
                salvage = s
            else:
                raise EvalError("benefitcost: Salvage یا اسکالر است یا "
                                "برای هر گزینه یک مقدار دارد")
            if np.any(salvage < 0) or not np.all(np.isfinite(salvage)):
                raise EvalError("benefitcost: Salvage نامنفی و متناهی است")
        t = np.arange(n, dtype=float)
        disc = (1.0 + rate) ** (-t)
        pv_b = benefits @ disc + salvage * disc[-1]
        pv_c = costs @ disc
        if np.any(pv_c <= 0):
            raise EvalError("benefitcost: ارزش فعلی هزینهٔ هر گزینه "
                            "باید مثبت باشد؛ وگرنه نسبت تعریف نمی‌شود")
        bcr = pv_b / pv_c
        net = pv_b - pv_c
        # Incremental BCR along ascending PV cost (mutually exclusive
        # choice): step k compares order(k+1) against order(k).
        order = np.argsort(pv_c, kind="stable")
        incremental = np.full(max(m - 1, 0), np.nan)
        for k in range(m - 1):
            lo, hi = order[k], order[k + 1]
            if pv_c[hi] > pv_c[lo]:
                incremental[k] = (pv_b[hi] - pv_b[lo]) / (pv_c[hi]
                                                           - pv_c[lo])
        best = int(np.argmax(net)) + 1 if np.max(net) > 0 else 0
        fields = ["pvBenefits", "pvCosts", "netPV", "costOrder",
                  "incrementalBCR", "recommended", "acceptable"]
        row = {
            "pvBenefits": pv_b.reshape(-1, 1),
            "pvCosts": pv_c.reshape(-1, 1),
            "netPV": net.reshape(-1, 1),
            "costOrder": (order + 1).astype(float).reshape(1, -1),
            "incrementalBCR": incremental.reshape(1, -1),
            "recommended": np.array([[float(best)]]),
            "acceptable": (bcr >= 1).reshape(-1, 1),
        }
        return multi_out(it, [bcr.reshape(-1, 1),
                              StructArray(fields, [[row]])])

    return {"benefitcost": (
        benefitcost,
        "[bcr, info] = benefitcost(rate, benefits, costs, "
        "'Salvage', s)\n"
        "نسبت منفعت به هزینه: ارزش فعلی منفعت‌ها (به‌علاوهٔ ارزش "
        "اسقاط s در پایان) بر ارزش فعلی هزینه‌ها، با جریان‌های نامنفی "
        "دوره‌های 0 تا n-1. benefits و costs ماتریس باشند، هر سطر یک "
        "گزینهٔ ناسازگار است و bcr ستونی برمی‌گردد. info ارزش فعلی‌ها، "
        "PV خالص، ترتیب صعودی هزینه و BCR افزایشی هر گام به گزینهٔ "
        "گران‌تر (روش درست انتخاب میان گزینه‌های ناسازگار) و گزینهٔ "
        "پیشنهادی با بیشترین PV خالص مثبت (صفر یعنی هیچ‌کدام) را دارد.\n"
        "مثال: [bcr, info] = benefitcost(0.1, [0 660 660], "
        "[1000 0 0])",
        (-1, 2), "مالی و اقتصادسنجی")}
