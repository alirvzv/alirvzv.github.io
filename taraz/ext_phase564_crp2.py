"""Phase 564: crp2 -- capacity requirements planning with finite
load leveling.

Stronger than the core crp: operations are back-scheduled through
the routing sequence (Sequence gives the operation order of each
item at each work centre, OpLead the queue+move+wait+run lead time
in periods of that operation), load is inflated by efficiency and
utilization, and an overload profile is then leveled by shifting
load into earlier periods with spare capacity (at most MaxShift
periods back, splitting allowed), reporting moved hours and any
overload that cannot be absorbed.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "جعبه‌ابزار مهندسی صنایع"
    OPTS = ["Setup", "Sequence", "OpLead", "Efficiency", "Utilization",
            "MaxShift"]

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"crp2: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"crp2: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"crp2: {what} ماتریس متناهی ناتهی است")
        return a

    def crp2(it, a):
        if len(a) < 3:
            raise EvalError("crp2: [load, leveled, info] = crp2(orders, "
                            "routing, capacity, ...)")
        orders = mat(a[0], "orders (کالا × دورهٔ سررسید)")
        routing = mat(a[1], "routing (کالا × مرکز، ساعت هر واحد)")
        capacity = mat(a[2], "capacity (مرکز × دوره، ساعت)")
        n, T = orders.shape
        if routing.shape[0] != n:
            raise EvalError("crp2: سطرهای routing باید شمار کالاها باشد")
        C = routing.shape[1]
        if capacity.shape == (C, 1):
            capacity = np.repeat(capacity, T, axis=1)
        if capacity.shape != (C, T):
            raise EvalError(f"crp2: capacity باید {C}×{T} یا بردار {C} مرکزی باشد")
        if n > 200 or C > 100 or T > 260:
            raise EvalError("crp2: حداکثر 200 کالا، 100 مرکز و 260 دوره")
        if np.any(orders < 0) or np.any(routing < 0) or np.any(capacity < 0):
            raise EvalError("crp2: سفارش و مسیریابی و ظرفیت نامنفی‌اند")
        opts = H["name_value"]("crp2", list(a[3:]), OPTS)

        def same(v, what, shape):
            x = mat(v, what)
            if x.shape == (1, 1):
                x = np.full(shape, x[0, 0])
            if x.shape != shape:
                raise EvalError(f"crp2: {what} باید {shape[0]}×{shape[1]} باشد")
            return x

        setup = same(opts["Setup"], "Setup", (n, C)) \
            if "Setup" in opts else np.zeros((n, C))
        oplead = same(opts["OpLead"], "OpLead", (n, C)) \
            if "OpLead" in opts else np.zeros((n, C))
        if "Sequence" in opts:
            seq = same(opts["Sequence"], "Sequence", (n, C))
        else:
            # Default: centres visited in column order where routing > 0.
            seq = np.where(routing > 0,
                           np.arange(1, C + 1)[None, :], 0).astype(float)
        eff = np.ones(C)
        util_f = np.ones(C)
        for nm, dst in (("Efficiency", eff), ("Utilization", util_f)):
            if nm in opts:
                v = mat(opts[nm], nm).ravel()
                if v.size == 1:
                    dst[:] = v[0]
                elif v.size == C:
                    dst[:] = v
                else:
                    raise EvalError(f"crp2: {nm} اسکالر یا بردار {C} مرکزی است")
                if np.any((dst <= 0) | (dst > 1)):
                    raise EvalError(f"crp2: {nm} میان 0 و 1 است")
        max_shift = int(H["scalar"](opts["MaxShift"])) \
            if "MaxShift" in opts else T
        if max_shift < 0:
            raise EvalError("crp2: MaxShift نامنفی است")
        if np.any(setup < 0) or np.any(oplead < 0) or \
                np.any(oplead != np.round(oplead)):
            raise EvalError("crp2: Setup نامنفی و OpLead شمار صحیح دوره است")
        if np.any(seq < 0) or np.any(seq != np.round(seq)):
            raise EvalError("crp2: Sequence شمار صحیح نامنفی است (0 یعنی "
                            "کالا از آن مرکز نمی‌گذرد)")
        for i in range(n):
            used = seq[i][seq[i] > 0]
            if used.size != np.unique(used).size:
                raise EvalError(f"crp2: Sequence کالای {i + 1} تکراری دارد")
            if np.any((routing[i] > 0) & (seq[i] == 0)):
                raise EvalError(f"crp2: کالای {i + 1} در مرکزی ساعت اجرا "
                                "دارد ولی Sequence آن صفر است")

        # Offset of each operation: lead time of all later operations.
        offset = np.zeros((n, C), dtype=int)
        for i in range(n):
            for c in range(C):
                if seq[i, c] > 0:
                    later = (seq[i] > seq[i, c])
                    offset[i, c] = int(oplead[i][later].sum())
        load = np.zeros((C, T))
        pre = np.zeros(C)
        for i in range(n):
            for c in range(C):
                if seq[i, c] == 0:
                    continue
                for t in range(T):
                    q = orders[i, t]
                    if q <= 0:
                        continue
                    hours = (setup[i, c] + q * routing[i, c]) / \
                        (eff[c] * util_f[c])
                    lt = t - offset[i, c]
                    if lt < 0:
                        pre[c] += hours
                        lt = 0
                    load[c, lt] += hours
        overload = np.maximum(load - capacity, 0.0)
        util = np.where(capacity > 0, load / np.maximum(capacity, 1e-12),
                        np.where(load > 0, np.inf, 0.0))

        # Finite leveling: walk periods forward; excess load moves to
        # the nearest earlier period with spare capacity (splitting).
        leveled = load.copy()
        moved = 0.0
        for c in range(C):
            for t in range(T):
                excess = leveled[c, t] - capacity[c, t]
                s = t - 1
                while excess > 1e-9 and s >= max(0, t - max_shift):
                    spare = capacity[c, s] - leveled[c, s]
                    if spare > 1e-9:
                        take = min(spare, excess)
                        leveled[c, s] += take
                        leveled[c, t] -= take
                        moved += take
                        excess -= take
                    s -= 1
        residual = np.maximum(leveled - capacity, 0.0)
        flat = int(np.argmax(util)) if util.size else 0
        b_centre, b_period = divmod(flat, T)
        fields = ["utilization", "overload", "residualOverload",
                  "preHorizonLoad", "movedHours", "bottleneckCentre",
                  "bottleneckPeriod", "peakUtilization", "feasible"]
        info = H["StructArray"](fields, [[{
            "utilization": util,
            "overload": overload,
            "residualOverload": residual,
            "preHorizonLoad": pre.reshape(1, -1),
            "movedHours": np.array([[moved]]),
            "bottleneckCentre": np.array([[float(b_centre + 1)]]),
            "bottleneckPeriod": np.array([[float(b_period + 1)]]),
            "peakUtilization": np.array([[float(util.max())]]),
            "feasible": H["logical_scalar"](bool(residual.max() <= 1e-9)),
        }]])
        return H["multi_out"](it, [load, leveled, info])

    help_text = (
        "[load, leveled, info] = crp2(orders, routing, capacity, 'Sequence', s, 'OpLead', l, ...)\n"
        "برنامه‌ریزی نیازمندی ظرفیت با هموارسازی محدود بار، قوی‌تر از crp: orders مقدار سفارش "
        "کالا×دورهٔ سررسید، routing ساعت اجرای هر واحد کالا×مرکز و capacity ساعت در دسترس مرکز×دوره "
        "است. Sequence ترتیب عملیات هر کالا در مرکزها (0 یعنی نمی‌گذرد؛ پیش‌فرض ترتیب ستون‌ها) و "
        "OpLead زمان پیشبرد هر عملیات به دوره (صف و جابه‌جایی و انتظار و اجرا) است؛ بار هر عملیات "
        "به اندازهٔ مجموع OpLead عملیات‌های بعدی از سررسید عقب می‌نشیند. Setup ساعت راه‌اندازی هر "
        "سفارش و Efficiency و Utilization ضرایب هر مرکزند که بار را باد می‌کنند. load بار نامحدود، "
        "leveled بار پس از انتقال اضافه‌بار به دوره‌های پیشینِ دارای ظرفیت خالی (حداکثر MaxShift دوره "
        "عقب، با امکان تکه‌شدن) و info بهره‌برداری و اضافه‌بار و بار پیش از افق و گلوگاه و شدنی‌بودن است.\n"
        "مثال: [load, leveled, info] = crp2([0 0 100], 0.1, [10 10 10], 'Setup', 5)")
    return {"crp2": (crp2, help_text, (-1, 3), CAT)}
