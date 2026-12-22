"""Phase 565: aps -- advanced planning & scheduling (finite capacity).

Jobs follow routings (machine sequence + processing and setup times
per operation), with release times, due dates and weights.  A
discrete-event dispatch simulation schedules every operation on its
machine respecting precedence and release times; five dispatch rules
(EDD, SPT, WSPT, critical ratio, ATC) are all simulated and the one
with the least total weighted tardiness (tie: least makespan) wins.
The schedule and per-rule metrics are reported, so the choice is
auditable rather than asserted.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "جعبه‌ابزار مهندسی صنایع"
    OPTS = ["Setup", "Release", "Due", "Weight", "Rule", "AtcK"]
    RULES = ["edd", "spt", "wspt", "cr", "atc"]

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"aps: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"aps: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"aps: {what} ماتریس متناهی ناتهی است")
        return a

    def simulate(rule, seq, proc, setup, release, due, weight, atc_k):
        J, K = seq.shape
        total_ops = int(np.sum(seq > 0))
        next_op = np.zeros(J, dtype=int)       # next operation index
        job_ready = release.copy()
        remaining = np.array([proc[j][seq[j] > 0].sum() +
                              setup[j][seq[j] > 0].sum()
                              for j in range(J)])
        machines = int(seq.max())
        machine_free = np.zeros(machines)
        rows = []
        t = 0.0
        done = 0
        p_avg = float(np.mean(proc[seq > 0])) if total_ops else 1.0
        guard = 0
        while done < total_ops:
            guard += 1
            if guard > 100 * (total_ops + J + 10):
                raise EvalError("aps: زمان‌بندی همگرا نشد")
            # Operations that can start now: predecessor finished,
            # job released, machine free.
            ready = []
            for j in range(J):
                k = next_op[j]
                while k < K and seq[j, k] == 0:
                    k += 1
                next_op[j] = k
                if k >= K:
                    continue
                m = int(seq[j, k]) - 1
                if job_ready[j] <= t + 1e-9 and \
                        machine_free[m] <= t + 1e-9:
                    p = setup[j, k] + proc[j, k]
                    if rule == "edd":
                        key = due[j]
                    elif rule == "spt":
                        key = p
                    elif rule == "wspt":
                        key = p / weight[j]
                    elif rule == "cr":
                        key = (due[j] - t) / max(remaining[j], 1e-12)
                    else:  # atc: apparent tardiness cost index
                        slack = max(due[j] - remaining[j] - t, 0.0)
                        key = -(weight[j] / max(p, 1e-12)) * \
                            np.exp(-slack / (atc_k * p_avg))
                    ready.append((key, due[j], j, k, m, p))
            if not ready:
                # Advance to the next release or machine-free time.
                future = [job_ready[j] for j in range(J)
                          if next_op[j] < K and job_ready[j] > t + 1e-9]
                future += [machine_free[m] for m in range(machines)
                           if machine_free[m] > t + 1e-9]
                if not future:
                    raise EvalError("aps: زمان‌بندی همگرا نشد")
                t = min(future)
                continue
            # One operation per machine per instant: take the best key
            # among contenders for each free machine, start them all.
            ready.sort()
            used_machines = set()
            started = 0
            for key, _, j, k, m, p in ready:
                if m in used_machines:
                    continue
                used_machines.add(m)
                start = t
                finish = t + p
                rows.append([j + 1, k + 1, m + 1, start, finish])
                machine_free[m] = finish
                job_ready[j] = finish
                remaining[j] -= p
                next_op[j] = k + 1
                done += 1
                started += 1
            if started == 0:
                raise EvalError("aps: زمان‌بندی همگرا نشد")
        rows.sort(key=lambda r: (r[3], r[2], r[0]))
        sched = np.array(rows, dtype=float)
        completion = np.zeros(J)
        for r in rows:
            completion[int(r[0]) - 1] = max(completion[int(r[0]) - 1], r[4])
        tard = np.maximum(completion - due, 0.0)
        metrics = {
            "makespan": float(completion.max()) if J else 0.0,
            "weightedTardiness": float(np.dot(weight, tard)),
            "totalTardiness": float(tard.sum()),
            "maxLateness": float(np.max(completion - due)),
            "meanFlow": float(np.mean(completion - release)),
            "tardyJobs": float(np.sum(tard > 1e-9)),
        }
        return sched, completion, metrics

    def aps(it, a):
        if len(a) < 2:
            raise EvalError("aps: [schedule, info] = aps(sequence, proc, "
                            "'Due', d, ...)")
        seq = mat(a[0], "sequence (کار × عملیات، شمارهٔ ماشین)")
        proc = mat(a[1], "proc (کار × عملیات، زمان اجرا)")
        if seq.shape != proc.shape:
            raise EvalError("aps: sequence و proc هم‌اندازه‌اند")
        J, K = seq.shape
        if J > 500 or K > 50:
            raise EvalError("aps: حداکثر 500 کار و 50 عملیات هر کار")
        if np.any(seq < 0) or np.any(seq != np.round(seq)):
            raise EvalError("aps: sequence شمارهٔ صحیح ماشین است (0 یعنی "
                            "عملیات نیست)")
        if np.any(proc < 0) or np.any((seq == 0) & (proc > 0)):
            raise EvalError("aps: proc نامنفی است و هرجا sequence صفر است "
                            "proc هم صفر است")
        if np.any((seq > 0) & (proc <= 0)):
            raise EvalError("aps: هر عملیات زمان اجرای مثبت می‌خواهد")
        if not np.any(seq > 0):
            raise EvalError("aps: دست‌کم یک عملیات لازم است")
        opts = H["name_value"]("aps", list(a[2:]), OPTS)
        setup = np.zeros_like(proc)
        if "Setup" in opts:
            setup = mat(opts["Setup"], "Setup")
            if setup.shape == (1, 1):
                setup = np.full_like(proc, setup[0, 0])
            if setup.shape != proc.shape or np.any(setup < 0):
                raise EvalError("aps: Setup هم‌اندازهٔ proc و نامنفی است")

        def vec(name, default):
            if name not in opts:
                return np.full(J, float(default))
            v = mat(opts[name], name).ravel()
            if v.size == 1:
                return np.full(J, float(v[0]))
            if v.size != J:
                raise EvalError(f"aps: {name} اسکالر یا بردار {J} کاری است")
            return v

        release = vec("Release", 0.0)
        due = vec("Due", np.inf) if "Due" in opts else \
            np.full(J, 1e12)
        weight = vec("Weight", 1.0)
        if np.any(release < 0) or np.any(due < 0) or np.any(weight <= 0):
            raise EvalError("aps: Release و Due نامنفی و Weight مثبت است")
        atc_k = float(H["scalar"](opts["AtcK"])) if "AtcK" in opts else 2.0
        if atc_k <= 0:
            raise EvalError("aps: AtcK مثبت است")
        rule_req = opts.get("Rule", "best")
        if not isinstance(rule_req, str) or \
                rule_req.strip().lower() not in RULES + ["best"]:
            raise EvalError("aps: Rule یکی از edd و spt و wspt و cr و atc "
                            "و best است")
        rule_req = rule_req.strip().lower()

        results = {}
        for rule in RULES:
            results[rule] = simulate(rule, seq, proc, setup, release,
                                     due, weight, atc_k)
        if rule_req == "best":
            chosen = min(RULES, key=lambda r: (
                results[r][2]["weightedTardiness"],
                results[r][2]["makespan"], RULES.index(r)))
        else:
            chosen = rule_req
        sched, completion, m = results[chosen]
        table = np.array([[results[r][2]["weightedTardiness"],
                           results[r][2]["makespan"],
                           results[r][2]["totalTardiness"],
                           results[r][2]["tardyJobs"]] for r in RULES])
        fields = ["chosenRule", "ruleNames", "ruleTable", "completion",
                  "makespan", "weightedTardiness", "totalTardiness",
                  "maxLateness", "meanFlow", "tardyJobs"]
        info = H["StructArray"](fields, [[{
            "chosenRule": chosen,
            "ruleNames": H["CellArray"]([RULES]),
            "ruleTable": table,
            "completion": completion.reshape(1, -1),
            "makespan": np.array([[m["makespan"]]]),
            "weightedTardiness": np.array([[m["weightedTardiness"]]]),
            "totalTardiness": np.array([[m["totalTardiness"]]]),
            "maxLateness": np.array([[m["maxLateness"]]]),
            "meanFlow": np.array([[m["meanFlow"]]]),
            "tardyJobs": np.array([[m["tardyJobs"]]]),
        }]])
        return H["multi_out"](it, [sched, info])

    help_text = (
        "[schedule, info] = aps(sequence, proc, 'Due', d, 'Weight', w, 'Release', r, 'Setup', s, 'Rule', 'best')\n"
        "برنامه‌ریزی و زمان‌بندی پیشرفته با ظرفیت محدود: sequence ماشین هر عملیات هر کار "
        "(سطر کار، ستون عملیات به ترتیب مسیر؛ 0 یعنی عملیات نیست) و proc زمان اجرای آن است. "
        "شبیه‌سازی گسسته‌رویداد هر عملیات را با رعایت پیش‌نیازی مسیر و زمان رهاسازی روی ماشینش "
        "می‌نشاند؛ پنج قاعدهٔ اعزام edd و spt و wspt و cr (نسبت بحرانی) و atc (با پارامتر AtcK) "
        "همه شبیه‌سازی می‌شوند و Rule='best' کمترین دیرکرد وزن‌دار کل را برمی‌گزیند (تساوی با "
        "makespan کمتر). schedule سطر هر عملیات [job op machine start finish] و info قاعدهٔ "
        "برگزیده، جدول سنجهٔ هر پنج قاعده [weightedTardiness makespan totalTardiness tardyJobs]، "
        "زمان تکمیل هر کار و سنجه‌های برنامه است.\n"
        "مثال: [sched, info] = aps([1; 1; 1], [3; 2; 4], 'Due', [5 4 10], 'Weight', [1 10 1])")
    return {"aps": (aps, help_text, (-1, 2), CAT)}
