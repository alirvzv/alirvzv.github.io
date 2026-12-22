"""Phase 531: after-tax NPV with inflation (npv2).

Cash flows are pre-tax operating flows in constant (today's) prices at
t = 0..n-1.  They are inflated to nominal terms, taxed for t >= 1 on
nominal profit less the (nominal) depreciation charge, and discounted
at the Fisher nominal rate (1+real)(1+inflation)-1.  With no tax the
inflation cancels exactly, as it must.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, name):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr):
            raise EvalError(f"npv2: {name} باید بردار عددی حقیقی باشد")
        arr = np.asarray(arr, dtype=float)
        if arr.size == 0 or min(arr.shape) != 1:
            raise EvalError(f"npv2: {name} باید بردار ناتهی باشد")
        flat = arr.ravel()
        if not np.all(np.isfinite(flat)):
            raise EvalError(f"npv2: {name} نباید نامتناهی باشد")
        return flat

    def scalar(v, name):
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or np.iscomplexobj(arr) \
                or arr.size != 1:
            raise EvalError(f"npv2: {name} باید اسکالر عددی حقیقی باشد")
        x = float(np.asarray(arr, dtype=float).ravel()[0])
        if not np.isfinite(x):
            raise EvalError(f"npv2: {name} نباید نامتناهی باشد")
        return x

    def npv2(it, a):
        if len(a) < 2 or len(a) % 2:
            raise EvalError(
                "npv2 دو ورودی و گزینه‌های نام-مقدار می‌خواهد: "
                "[v, info] = npv2(rate, cashflows, 'Inflation', 0.05, "
                "'TaxRate', 0.3, 'Depreciation', dep)")
        rate = scalar(a[0], "rate (نرخ تنزیل حقیقی)")
        cf = vec(a[1], "cashflows (جریان‌های نقدی به قیمت ثابت)")
        if rate <= -1:
            raise EvalError("npv2: نرخ تنزیل حقیقی rate باید بزرگ‌تر "
                            "از ‎-1‎ باشد")
        opts = name_value("npv2", a[2:],
                          ["Inflation", "TaxRate", "Depreciation"])
        inflation = scalar(opts["Inflation"], "Inflation (نرخ تورم)") \
            if "Inflation" in opts else 0.0
        tax_rate = scalar(opts["TaxRate"], "TaxRate (نرخ مالیات)") \
            if "TaxRate" in opts else 0.0
        if inflation <= -1:
            raise EvalError("npv2: نرخ تورم Inflation باید بزرگ‌تر "
                            "از ‎-1‎ باشد")
        if not 0 <= tax_rate <= 1:
            raise EvalError("npv2: نرخ مالیات TaxRate میان 0 و 1 است")
        n = len(cf)
        if "Depreciation" in opts:
            dep_in = vec(opts["Depreciation"],
                         "Depreciation (استهلاک اسمی هر دوره)")
            if len(dep_in) == 1:
                dep = np.zeros(n)
                dep[1:] = dep_in[0]
            elif len(dep_in) == n:
                dep = dep_in.copy()
            else:
                raise EvalError(
                    "npv2: Depreciation یا اسکالر است (استهلاک هر دورهٔ "
                    "پس از دورهٔ صفر) یا برداری هم‌طول cashflows")
            if np.any(dep < 0):
                raise EvalError("npv2: استهلاک Depreciation نمی‌تواند "
                                "منفی باشد")
        else:
            dep = np.zeros(n)

        t = np.arange(n, dtype=float)
        nominal_cf = cf * (1.0 + inflation) ** t
        # Tax falls on nominal profit net of depreciation, from t=1 on;
        # the t=0 outlay is capital, not deductible income.  A loss
        # earns a tax credit (group relief), so tax may be negative.
        tax = np.zeros(n)
        tax[1:] = tax_rate * (nominal_cf[1:] - dep[1:])
        after_tax = nominal_cf - tax
        nominal_rate = (1.0 + rate) * (1.0 + inflation) - 1.0
        discounted = after_tax / (1.0 + nominal_rate) ** t
        value = float(np.sum(discounted))
        cumulative = np.cumsum(discounted)
        payback = float("inf")
        for k in range(n):
            if cumulative[k] >= 0:
                if k == 0:
                    payback = 0.0
                elif discounted[k] > 0:
                    payback = (k - 1) + (-cumulative[k - 1]
                                         / discounted[k])
                else:
                    payback = float(k)
                break
        pv_outlay = float(-np.sum(discounted[discounted < 0]))
        pv_inflow = float(np.sum(discounted[discounted > 0]))
        fields = ["nominalRate", "realRate", "inflation", "taxRate",
                  "nominalCashflows", "taxPaid", "afterTaxCashflows",
                  "discountedCashflows", "cumulativeNPV",
                  "discountedPayback", "profitabilityIndex"]
        row = {
            "nominalRate": num(nominal_rate),
            "realRate": num(rate),
            "inflation": num(inflation),
            "taxRate": num(tax_rate),
            "nominalCashflows": nominal_cf.reshape(1, -1),
            "taxPaid": tax.reshape(1, -1),
            "afterTaxCashflows": after_tax.reshape(1, -1),
            "discountedCashflows": discounted.reshape(1, -1),
            "cumulativeNPV": cumulative.reshape(1, -1),
            "discountedPayback": num(payback),
            "profitabilityIndex": num(pv_inflow / pv_outlay
                                       if pv_outlay > 0 else float("inf")),
        }
        return multi_out(it, [num(value), StructArray(fields, [[row]])])

    return {"npv2": (
        npv2,
        "[v, info] = npv2(rate, cashflows, 'Inflation', f, "
        "'TaxRate', tau, 'Depreciation', dep)\n"
        "ارزش فعلی خالص پس از مالیات و تورم: cashflows جریان‌های پیش "
        "از مالیات به قیمت ثابت در دوره‌های 0 تا n-1 است؛ با تورم f "
        "اسمی می‌شود، از دورهٔ 1 بر سود اسمی پس از کسر استهلاک اسمی "
        "dep مالیات tau می‌نشیند (زیان، اعتبار مالیاتی می‌آورد) و با "
        "نرخ اسمی فیشر (1+rate)(1+f)-1 تنزیل می‌شود؛ rate نرخ حقیقی "
        "است. dep اسکالر یعنی استهلاک هر دورهٔ پس از صفر. info نرخ "
        "اسمی، مالیات هر دوره، جریان پس از مالیات و تنزیل‌شده، NPV "
        "انباشته، دورهٔ بازگشت تنزیل‌شده و شاخص سودآوری را دارد.\n"
        "مثال: [v, info] = npv2(0.1, [-1000 600 600], 'Inflation', "
        "0.05, 'TaxRate', 0.3, 'Depreciation', [0 500 500])",
        (-1, 2), "مالی و اقتصادسنجی")}
