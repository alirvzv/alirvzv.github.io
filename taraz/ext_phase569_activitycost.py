"""Phase 569: activitycost -- activity-based costing (two-stage).

Stage 1 allocates resource costs to activities through resource
drivers (quantities or shares; each resource is allocated in
proportion to its driver row).  Stage 2 charges cost objects
through activity drivers at activity rates.  With practical
capacity given, rates use capacity and the cost of unused capacity
is reported instead of being loaded onto products; without it, all
activity cost is absorbed.  An optional traditional base shows the
cross-subsidy distortion of a single plantwide rate.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "جعبه‌ابزار مهندسی صنایع"
    OPTS = ["Capacity", "Units", "TraditionalBase", "DirectCost"]

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"activitycost: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"activitycost: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"activitycost: {what} ماتریس متناهی ناتهی است")
        return a

    def activitycost(it, a):
        if len(a) < 3:
            raise EvalError("activitycost: [objectCost, info] = "
                            "activitycost(resourceCost, resourceDrivers, "
                            "activityDrivers)")
        resource_cost = mat(a[0], "resourceCost").ravel()
        res_drv = mat(a[1], "resourceDrivers (منبع × فعالیت)")
        act_drv = mat(a[2], "activityDrivers (فعالیت × موضوع هزینه)")
        R = resource_cost.size
        if res_drv.shape[0] != R:
            raise EvalError("activitycost: سطرهای resourceDrivers باید "
                            "شمار منابع باشد")
        A = res_drv.shape[1]
        if act_drv.shape[0] != A:
            raise EvalError("activitycost: سطرهای activityDrivers باید "
                            "شمار فعالیت‌ها باشد")
        O = act_drv.shape[1]
        if R > 200 or A > 200 or O > 500:
            raise EvalError("activitycost: حداکثر 200 منبع و فعالیت و "
                            "500 موضوع هزینه")
        if np.any(resource_cost < 0) or np.any(res_drv < 0) or \
                np.any(act_drv < 0):
            raise EvalError("activitycost: هزینه‌ها و محرک‌ها نامنفی‌اند")
        if np.any((resource_cost > 0) & (res_drv.sum(axis=1) <= 0)):
            raise EvalError("activitycost: منبعی با هزینهٔ مثبت محرک صفر "
                            "دارد و تخصیصش ناممکن است")
        opts = H["name_value"]("activitycost", list(a[3:]), OPTS)

        def vec(name, size):
            if name not in opts:
                return None
            v = mat(opts[name], name).ravel()
            if v.size == 1:
                return np.full(size, float(v[0]))
            if v.size != size:
                raise EvalError(f"activitycost: {name} اسکالر یا بردار "
                                f"{size} عضوی است")
            return v

        capacity = vec("Capacity", A)
        units = vec("Units", O)
        trad_base = vec("TraditionalBase", O)
        direct = vec("DirectCost", O)
        if direct is None:
            direct = np.zeros(O)
        if np.any(direct < 0):
            raise EvalError("activitycost: DirectCost نامنفی است")
        if units is not None and np.any(units <= 0):
            raise EvalError("activitycost: Units مثبت است")
        if trad_base is not None and (np.any(trad_base < 0) or
                                      trad_base.sum() <= 0):
            raise EvalError("activitycost: TraditionalBase نامنفی با "
                            "مجموع مثبت است")

        # Stage 1: resources -> activities, proportional to drivers.
        row_sum = res_drv.sum(axis=1, keepdims=True)
        shares = np.where(row_sum > 0, res_drv / np.maximum(row_sum, 1e-12),
                          0.0)
        activity_cost = resource_cost @ shares
        # Stage 2: activities -> objects.
        used = act_drv.sum(axis=1)
        if capacity is not None:
            if np.any(capacity <= 0):
                raise EvalError("activitycost: Capacity مثبت است")
            if np.any(used > capacity + 1e-9):
                raise EvalError("activitycost: مصرف محرک از ظرفیت عملی "
                                "فعالیت بیشتر است")
            rates = activity_cost / capacity
            unused_qty = capacity - used
            unused_cost = unused_qty * rates
        else:
            if np.any((activity_cost > 0) & (used <= 0)):
                raise EvalError("activitycost: فعالیتی با هزینهٔ مثبت "
                                "محرک صفر دارد؛ Capacity بده تا هزینهٔ "
                                "ظرفیت بلااستفاده جدا شود")
            rates = np.where(used > 0, activity_cost / np.maximum(used, 1e-12),
                             0.0)
            unused_qty = np.zeros(A)
            unused_cost = np.zeros(A)
        charges = (rates[:, None] * act_drv).T     # object x activity
        overhead = charges.sum(axis=1)
        object_cost = direct + overhead
        total_resource = float(resource_cost.sum())
        trad = np.zeros(O)
        distortion = np.zeros(O)
        if trad_base is not None:
            trad = total_resource * trad_base / trad_base.sum()
            distortion = overhead - trad
        fields = ["activityCost", "rates", "charges", "overhead",
                  "directCost", "unitCost", "unusedQuantity",
                  "unusedCost", "totalResourceCost", "absorbedCost",
                  "traditionalOverhead", "distortion"]
        info = H["StructArray"](fields, [[{
            "activityCost": activity_cost.reshape(1, -1),
            "rates": rates.reshape(1, -1),
            "charges": charges,
            "overhead": overhead.reshape(1, -1),
            "directCost": direct.reshape(1, -1),
            "unitCost": (object_cost / units).reshape(1, -1)
            if units is not None else np.zeros((1, O)),
            "unusedQuantity": unused_qty.reshape(1, -1),
            "unusedCost": unused_cost.reshape(1, -1),
            "totalResourceCost": np.array([[total_resource]]),
            "absorbedCost": np.array([[float(overhead.sum())]]),
            "traditionalOverhead": trad.reshape(1, -1),
            "distortion": distortion.reshape(1, -1),
        }]])
        return H["multi_out"](it, [object_cost.reshape(1, -1), info])

    help_text = (
        "[objectCost, info] = activitycost(resourceCost, resourceDrivers, activityDrivers, 'Capacity', c, 'Units', u)\n"
        "هزینه‌یابی بر مبنای فعالیت دومرحله‌ای: resourceCost هزینهٔ هر منبع، resourceDrivers مصرف "
        "محرک منابع در فعالیت‌ها (منبع×فعالیت؛ هر منبع به نسبت سطرش تخصیص می‌یابد) و activityDrivers "
        "مصرف محرک فعالیت‌ها در موضوع‌های هزینه (فعالیت×موضوع) است. با Capacity ظرفیت عملی هر فعالیت، "
        "نرخ فعالیت بر ظرفیت حساب و هزینهٔ ظرفیت بلااستفاده جدا گزارش می‌شود و روی محصول نمی‌نشیند؛ "
        "بی آن همهٔ هزینه جذب می‌شود. DirectCost هزینهٔ مستقیم هر موضوع و Units شمار واحد آن برای "
        "بهای واحد است و TraditionalBase مبنای روش سنتی تک‌نرخی را می‌دهد تا انحراف یارانهٔ متقاطع "
        "distortion (سربار ABC منهای سنتی) دیده شود. info هزینه و نرخ هر فعالیت، ماتریس charges "
        "موضوع×فعالیت و موازنهٔ کل است.\n"
        "مثال: [cost, info] = activitycost([1000 600], [75 25; 50 50], [70 30; 10 40], 'Units', [100 50])")
    return {"activitycost": (activitycost, help_text, (-1, 2), CAT)}
