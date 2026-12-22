"""Phase 259: parallel-machine list scheduling, LPT and SPT (schedpm)."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def schedpm(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "schedpm دو یا سه ورودی می‌خواهد: "
                "[assign, loads, makespan, schedule, info] = "
                "schedpm(p, m, rule)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("schedpm: p باید بردار عددی باشد، نه رشته")
        P = H["as_array"](a[0])
        if np.iscomplexobj(P):
            if np.any(P.imag != 0):
                raise EvalError("schedpm: p نباید مختلط باشد")
            P = P.real
        P = np.asarray(P, dtype=float)
        if P.ndim != 2 or min(P.shape) > 1 or P.size == 0:
            raise EvalError(
                "schedpm: p باید بردار ناتهی زمان‌های پردازش باشد")
        p = P.reshape(-1)
        if H["text_of"](a[1]) is not None:
            raise EvalError("schedpm: m باید عدد باشد، نه رشته")
        m_a = np.asarray(H["as_array"](a[1]), dtype=float)
        if m_a.size != 1:
            raise EvalError("schedpm: m باید یک عدد اسکالر باشد")
        m_f = float(m_a.reshape(-1)[0])
        if not np.isfinite(m_f) or m_f != np.floor(m_f) or m_f < 1:
            raise EvalError("schedpm: شمار ماشین‌ها m باید عدد صحیح مثبت باشد")
        m = int(m_f)
        rule = "lpt"
        if len(a) == 3:
            text = H["text_of"](a[2])
            if text is None or text.strip().lower() not in ("lpt", "spt"):
                raise EvalError(
                    "schedpm: قاعده یکی از 'lpt' و 'spt' است")
            rule = text.strip().lower()
        if not np.all(np.isfinite(p)):
            raise EvalError("schedpm: زمان‌های پردازش باید متناهی باشند")
        if np.any(p <= 0):
            raise EvalError("schedpm: زمان پردازش هر کار باید مثبت باشد")
        # List scheduling on identical parallel machines: jobs in rule
        # order (index order on ties), each to the least-loaded machine
        # (smallest machine number on ties). All jobs released at 0.
        if rule == "lpt":
            order = sorted(range(p.size), key=lambda i: (-p[i], i))
        else:
            order = sorted(range(p.size), key=lambda i: (p[i], i))
        loads = np.zeros(m)
        assign = np.zeros(p.size, dtype=int)
        completion = np.zeros(p.size)
        schedule = [[] for _ in range(m)]
        for i in order:
            machine = int(np.argmin(loads))
            assign[i] = machine + 1
            loads[machine] += p[i]
            completion[i] = loads[machine]
            schedule[machine].append(i)
        makespan = float(loads.max())
        lower = max(float(p.max()), float(p.sum()) / m)
        info = H["StructArray"](
            ["rule", "lowerBound", "ratio", "meanCompletion", "totalFlow"],
            [[{"rule": rule,
               "lowerBound": np.array([[lower]]),
               "ratio": np.array([[makespan / lower]]),
               "meanCompletion": np.array([[float(completion.mean())]]),
               "totalFlow": np.array([[float(completion.sum())]])}]])
        schedule_cell = H["CellArray"]([
            [np.array([[i + 1 for i in jobs]], dtype=float)
             if jobs else np.empty((1, 0))]
            for jobs in schedule])
        return H["multi_out"](it, [
            assign.reshape(1, -1).astype(float),
            loads.reshape(1, -1), np.array([[makespan]]),
            schedule_cell, info])

    help_text = (
        "[assign, loads, makespan, schedule, info] = schedpm(p, m, rule)\n"
        "زمان‌بندی فهرستی روی m ماشین موازی یکسان: p(i) زمان پردازش کار i "
        "است و همهٔ کارها در زمان صفر آماده‌اند. rule یکی از 'lpt' "
        "(پیش‌فرض: کار بلندتر نخست، برای کوتاه‌کردن makespan) و 'spt' "
        "(کار کوتاه‌تر نخست، برای میانگین زمان تکمیل کمتر) است؛ هر کار به "
        "کم‌بارترین ماشین می‌رود و تساوی‌ها با شمارهٔ کوچک‌تر شکسته "
        "می‌شوند. assign(i) ماشین کار i، loads بار هر ماشین، makespan "
        "زمان پایان آخرین کار و schedule سلول‌آرایهٔ ترتیب کارهای هر ماشین "
        "است. info ساختار rule/lowerBound/ratio/meanCompletion/totalFlow "
        "است: lowerBound کران پایین بیشینهٔ بلندترین کار و میانگین بار، و "
        "ratio نسبت makespan به آن کران است. خروجی تکی همان assign است.\n"
        "مثال: [assign, loads, makespan] = schedpm([7 6 5 4 3], 2, 'lpt')")
    return {"schedpm": (schedpm, help_text, (-1, 5),
                        "جعبه‌ابزار مهندسی صنایع")}
