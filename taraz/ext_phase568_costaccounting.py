"""Phase 568: costaccounting (process costing) + jobcost (job order).

costaccounting computes equivalent units and cost assignment by BOTH
weighted-average and FIFO from one production report, so the two
methods reconcile against the same total cost to account for.
jobcost builds a job cost sheet with direct material, direct labour
and applied overhead -- plantwide rate, or departmental rates when
per-department bases are given -- plus under/over-applied overhead
against actual overhead.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "جعبه‌ابزار مهندسی صنایع"

    def mat(v, what, fn):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"{fn}: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"{fn}: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"{fn}: {what} ماتریس متناهی ناتهی است")
        return a

    def costaccounting(it, a):
        # costaccounting(units, pct, costs, 'Method', 'fifo')
        # units = [begWip started completed endWip]
        # pct   = [begMat begConv; endMat endConv]  (fractions)
        # costs = [begMat begConv; curMat curConv]
        if len(a) < 3:
            raise EvalError("costaccounting: [table, info] = "
                            "costaccounting(units, pct, costs)")
        units = mat(a[0], "units", "costaccounting").ravel()
        pct = mat(a[1], "pct", "costaccounting")
        costs = mat(a[2], "costs", "costaccounting")
        if units.size != 4:
            raise EvalError("costaccounting: units چهار عدد است: "
                            "[begWip started completed endWip]")
        if pct.shape != (2, 2) or costs.shape != (2, 2):
            raise EvalError("costaccounting: pct و costs هر دو 2×2‌اند: "
                            "سطر نخست آغازین و سطر دوم جاری/پایانی، "
                            "ستون‌ها مواد و تبدیل")
        beg, started, completed, end = units
        if np.any(units < 0) or np.any(costs < 0):
            raise EvalError("costaccounting: واحدها و هزینه‌ها نامنفی‌اند")
        if np.any((pct < 0) | (pct > 1)):
            raise EvalError("costaccounting: درصد تکمیل کسر میان 0 و 1 است")
        if abs(beg + started - completed - end) > 1e-6:
            raise EvalError("costaccounting: موازنهٔ واحدها برقرار نیست: "
                            "begWip + started باید completed + endWip باشد")
        if completed < beg:
            raise EvalError("costaccounting: completed از begWip کمتر است؛ "
                            "روش FIFO در این حالت معنا ندارد")
        opts = H["name_value"]("costaccounting", list(a[3:]), ["Method"])
        method = opts.get("Method", "weighted")
        if not isinstance(method, str) or \
                method.strip().lower() not in ("weighted", "fifo"):
            raise EvalError("costaccounting: Method یا 'weighted' است یا 'fifo'")
        method = method.strip().lower()

        def solve(m):
            # Returns rows [materials; conversion] x
            # [equivalentUnits costPerEU costCompleted costEndWip]
            out = np.zeros((2, 4))
            for k in range(2):
                if m == "weighted":
                    eu = completed + end * pct[1, k]
                    pool = costs[0, k] + costs[1, k]
                    rate = pool / eu if eu > 0 else 0.0
                    done_cost = completed * rate
                    end_cost = end * pct[1, k] * rate
                else:
                    eu = beg * (1 - pct[0, k]) + (completed - beg) + \
                        end * pct[1, k]
                    rate = costs[1, k] / eu if eu > 0 else 0.0
                    done_cost = costs[0, k] + \
                        beg * (1 - pct[0, k]) * rate + \
                        (completed - beg) * rate
                    end_cost = end * pct[1, k] * rate
                out[k] = [eu, rate, done_cost, end_cost]
            return out

        weighted = solve("weighted")
        fifo = solve("fifo")
        table = weighted if method == "weighted" else fifo
        total = float(costs.sum())
        fields = ["method", "weighted", "fifo", "totalToAccount",
                  "costCompleted", "costEndWip", "unitCostCompleted"]
        info = H["StructArray"](fields, [[{
            "method": method,
            "weighted": weighted,
            "fifo": fifo,
            "totalToAccount": np.array([[total]]),
            "costCompleted": np.array([[float(table[:, 2].sum())]]),
            "costEndWip": np.array([[float(table[:, 3].sum())]]),
            "unitCostCompleted": np.array(
                [[float(table[:, 2].sum() / completed)]
                 if completed > 0 else [0.0]]),
        }]])
        return H["multi_out"](it, [table, info])

    def jobcost(it, a):
        # jobcost(material, labour, base, overheadBudget, baseBudget,
        #         'ActualOverhead', x, 'Units', q)
        # Departmental: base/overheadBudget/baseBudget are vectors per
        # department; plantwide when scalars.
        if len(a) < 5:
            raise EvalError("jobcost: [sheet, info] = jobcost(material, "
                            "labour, base, overheadBudget, baseBudget)")
        fn = "jobcost"
        material = float(H["scalar"](a[0]))
        labour = float(H["scalar"](a[1]))
        base = mat(a[2], "base", fn).ravel()
        oh_budget = mat(a[3], "overheadBudget", fn).ravel()
        base_budget = mat(a[4], "baseBudget", fn).ravel()
        if not (base.size == oh_budget.size == base_budget.size):
            raise EvalError("jobcost: base و overheadBudget و baseBudget "
                            "هم‌طول‌اند (اسکالر یعنی نرخ سراسری کارخانه)")
        if material < 0 or labour < 0 or np.any(base < 0) or \
                np.any(oh_budget < 0) or np.any(base_budget <= 0):
            raise EvalError("jobcost: هزینه‌ها و مبنا نامنفی و baseBudget "
                            "مثبت است")
        opts = H["name_value"](fn, list(a[5:]),
                               ["ActualOverhead", "Units"])
        rates = oh_budget / base_budget
        applied = base * rates
        sheet = np.column_stack([np.arange(1, base.size + 1), base,
                                 rates, applied])
        total = material + labour + float(applied.sum())
        units = float(H["scalar"](opts["Units"])) if "Units" in opts else 0.0
        if units < 0:
            raise EvalError("jobcost: Units نامنفی است")
        variance = 0.0
        if "ActualOverhead" in opts:
            actual = float(H["scalar"](opts["ActualOverhead"]))
            if actual < 0:
                raise EvalError("jobcost: ActualOverhead نامنفی است")
            # Positive = under-applied (actual exceeds applied).
            variance = actual - float(applied.sum())
        fields = ["material", "labour", "appliedOverhead", "totalCost",
                  "unitCost", "overheadVariance", "departmental"]
        info = H["StructArray"](fields, [[{
            "material": np.array([[material]]),
            "labour": np.array([[labour]]),
            "appliedOverhead": np.array([[float(applied.sum())]]),
            "totalCost": np.array([[total]]),
            "unitCost": np.array([[total / units if units > 0 else 0.0]]),
            "overheadVariance": np.array([[variance]]),
            "departmental": H["logical_scalar"](bool(base.size > 1)),
        }]])
        return H["multi_out"](it, [sheet, info])

    help_ca = (
        "[table, info] = costaccounting(units, pct, costs, 'Method', 'weighted')\n"
        "هزینه‌یابی فرآیندی: units چهار عدد [begWip started completed endWip] با موازنهٔ واحدها، "
        "pct درصد تکمیل 2×2 (سطرها آغازین و پایانی، ستون‌ها مواد و تبدیل، به کسر) و costs هزینه‌های "
        "2×2 (سطرها آغازین و دورهٔ جاری) است. هر دو روش میانگین موزون و FIFO از یک گزارش تولید "
        "حساب می‌شوند و در info.weighted و info.fifo می‌آیند تا با کل هزینهٔ قابل‌حساب موازنه شوند؛ "
        "table روش برگزیده با سطرهای مواد و تبدیل و ستون‌های [equivalentUnits costPerEU "
        "costCompleted costEndWip] است و info هزینهٔ کالای تکمیل‌شده و موجودی پایان و بهای هر واحد را دارد.\n"
        "مثال: [table, info] = costaccounting([200 1000 900 300], [1 0.6; 1 0.4], [2000 1800; 10000 9000])")
    help_jc = (
        "[sheet, info] = jobcost(material, labour, base, overheadBudget, baseBudget, 'Units', q)\n"
        "برگهٔ هزینهٔ سفارش کار: مواد مستقیم و دستمزد مستقیم و سربار جذب‌شده با نرخ ازپیش‌تعیین‌شدهٔ "
        "overheadBudget/baseBudget روی مبنای base (مثلاً ساعت کار مستقیم). اگر base و بودجه‌ها بردار "
        "باشند نرخ هر دپارتمان جداگانه حساب می‌شود، وگرنه نرخ سراسری کارخانه است. sheet سطر هر "
        "دپارتمان [dept base rate applied] و info جمع هزینه، بهای هر واحد با Units و انحراف سربار "
        "با ActualOverhead است (مثبت یعنی جذب کمتر از واقع).\n"
        "مثال: [sheet, info] = jobcost(5000, 3000, [100 50], [20000 9000], [1000 300], 'Units', 100)")
    return {"costaccounting": (costaccounting, help_ca, (-1, 2), CAT),
            "jobcost": (jobcost, help_jc, (-1, 2), CAT)}
