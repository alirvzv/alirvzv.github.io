"""Phase 803: unitcommitment -- thermal unit commitment by MILP.

Generator rows are [Pmin Pmax a b c startupCost minUp minDown
rampUp rampDown initStatus]; load is the MW demand of each hour.
The mixed-integer program (HiGHS through scipy.optimize.milp)
decides commitment, startup/shutdown, dispatch, minimum up/down
times, ramp limits (a starting unit may reach at most Pmin in its
first hour) and an optional reserve margin.  Quadratic fuel cost
is piecewise-linearised in four segments above Pmin, which is
exact when a = 0; the reported totalCost re-evaluates the true
quadratic cost at the solution.  initStatus assumes the unit has
already spent its minimum time in that state.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def unitcommitment(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "unitcommitment دو یا سه ورودی می‌خواهد: "
                "[u, info] = unitcommitment(gen, load, reserve)")
        try:
            gen = np.asarray(H["as_array"](a[0]), dtype=float)
            load = np.asarray(H["as_array"](a[1]), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError("unitcommitment: ورودی‌ها عددی‌اند") \
                from None
        if gen.ndim != 2 or gen.shape[1] != 11 or gen.shape[0] == 0:
            raise EvalError(
                "unitcommitment: gen ماتریس ۱۱ ستونی "
                "[Pmin Pmax a b c startup minUp minDown rampUp "
                "rampDown initStatus] است")
        if load.size == 0 or min(load.shape) != 1:
            raise EvalError("unitcommitment: load بردار بار ساعتی "
                            "است")
        load = load.ravel()
        if not (np.all(np.isfinite(gen))
                and np.all(np.isfinite(load))):
            raise EvalError("unitcommitment: عضو نامتناهی پذیرفته "
                            "نیست")
        reserve = 0.0
        if len(a) == 3:
            try:
                reserve = float(H["scalar"](a[2]))
            except (EvalError, TypeError, ValueError):
                raise EvalError("unitcommitment: reserve اسکالر "
                                "است") from None
            if not math.isfinite(reserve) or reserve < 0:
                raise EvalError("unitcommitment: reserve کسر "
                                "نامنفی ذخیره است")
        n, horizon = gen.shape[0], len(load)
        if n > 10 or horizon > 48:
            raise EvalError("unitcommitment: بیش از ۱۰ واحد یا ۴۸ "
                            "ساعت پذیرفته نیست")
        pmin, pmax = gen[:, 0], gen[:, 1]
        qa, qb, qc = gen[:, 2], gen[:, 3], gen[:, 4]
        startup = gen[:, 5]
        min_up, min_down = gen[:, 6], gen[:, 7]
        ramp_up, ramp_down = gen[:, 8], gen[:, 9]
        init = gen[:, 10]
        if np.any(pmin < 0) or np.any(pmax < pmin) \
                or np.any(qa < 0) or np.any(startup < 0):
            raise EvalError("unitcommitment: Pmin و a و هزینهٔ "
                            "راه‌اندازی نامنفی و Pmax >= Pmin است")
        if not np.all(min_up == np.round(min_up)) \
                or not np.all(min_down == np.round(min_down)) \
                or np.any(min_up < 1) or np.any(min_down < 1):
            raise EvalError("unitcommitment: minUp و minDown عدد "
                            "صحیح مثبت‌اند")
        if np.any(ramp_up <= 0) or np.any(ramp_down <= 0):
            raise EvalError("unitcommitment: نرخ شیب‌ها مثبت‌اند")
        if not np.all(np.isin(init, [0, 1])) or np.any(load < 0):
            raise EvalError("unitcommitment: initStatus صفر یا یک "
                            "و بار نامنفی است")
        if np.any(load > pmax.sum() + 1e-9):
            raise EvalError("unitcommitment: بار ساعتی از ظرفیت "
                            "کل واحدها بیشتر است")
        seg = 4
        # Variable blocks: P, u, v (startup), w (shutdown),
        # then seg increment blocks.  Index (block, i, t).
        blocks = 4 + seg
        nvar = blocks * n * horizon

        def idx(block, i, t):
            return (block * n + i) * horizon + t

        cvec = np.zeros(nvar)
        width = (pmax - pmin) / seg
        for i in range(n):
            for t in range(horizon):
                cvec[idx(1, i, t)] = (qa[i] * pmin[i] ** 2
                                      + qb[i] * pmin[i] + qc[i])
                cvec[idx(2, i, t)] = startup[i]
                for s in range(seg):
                    mid = pmin[i] + (s + 0.5) * width[i]
                    cvec[idx(4 + s, i, t)] = 2 * qa[i] * mid + qb[i]
        lb = np.zeros(nvar)
        ub = np.full(nvar, np.inf)
        integrality = np.zeros(nvar)
        for i in range(n):
            for t in range(horizon):
                ub[idx(0, i, t)] = pmax[i]
                for block in (1, 2, 3):
                    ub[idx(block, i, t)] = 1.0
                    integrality[idx(block, i, t)] = 1
                for s in range(seg):
                    ub[idx(4 + s, i, t)] = width[i]
        rows, lo_b, hi_b = [], [], []

        def add(coefs, lo, hi):
            row = np.zeros(nvar)
            for j, v in coefs:
                row[j] += v
            rows.append(row)
            lo_b.append(lo)
            hi_b.append(hi)

        for t in range(horizon):
            add([(idx(0, i, t), 1.0) for i in range(n)],
                load[t], load[t])
            if reserve > 0:
                add([(idx(1, i, t), pmax[i]) for i in range(n)],
                    load[t] * (1.0 + reserve), np.inf)
        for i in range(n):
            for t in range(horizon):
                # P = Pmin u + sum of segment increments.
                add([(idx(0, i, t), 1.0), (idx(1, i, t), -pmin[i])]
                    + [(idx(4 + s, i, t), -1.0)
                       for s in range(seg)], 0.0, 0.0)
                # P <= Pmax u.
                add([(idx(0, i, t), 1.0), (idx(1, i, t), -pmax[i])],
                    -np.inf, 0.0)
                u_prev = init[i] if t == 0 else None
                # v >= u_t - u_{t-1}; w >= u_{t-1} - u_t.
                if t == 0:
                    add([(idx(2, i, t), 1.0), (idx(1, i, t), -1.0)],
                        -u_prev, np.inf)
                    add([(idx(3, i, t), 1.0), (idx(1, i, t), 1.0)],
                        u_prev, np.inf)
                    # v and w exact, not just lower bounds: a
                    # free v would relax the ramp constraints.
                    add([(idx(2, i, t), 1.0)], -np.inf,
                        1.0 - u_prev)
                    add([(idx(3, i, t), 1.0)], -np.inf, u_prev)
                else:
                    add([(idx(2, i, t), 1.0), (idx(1, i, t), -1.0),
                         (idx(1, i, t - 1), 1.0)], 0.0, np.inf)
                    add([(idx(3, i, t), 1.0), (idx(1, i, t), 1.0),
                         (idx(1, i, t - 1), -1.0)], 0.0, np.inf)
                    add([(idx(2, i, t), 1.0), (idx(1, i, t), -1.0)],
                        -np.inf, 0.0)
                    add([(idx(2, i, t), 1.0),
                         (idx(1, i, t - 1), 1.0)], -np.inf, 1.0)
                    add([(idx(3, i, t), 1.0),
                         (idx(1, i, t - 1), -1.0)], -np.inf, 0.0)
                    add([(idx(3, i, t), 1.0), (idx(1, i, t), 1.0)],
                        -np.inf, 1.0)
                    # Ramp up: P_t - P_{t-1} <= rampUp u_{t-1}
                    # + Pmin v_t.
                    add([(idx(0, i, t), 1.0),
                         (idx(0, i, t - 1), -1.0),
                         (idx(1, i, t - 1), -ramp_up[i]),
                         (idx(2, i, t), -pmin[i])], -np.inf, 0.0)
                    # Ramp down: P_{t-1} - P_t <= rampDown u_t
                    # + Pmin w_t.
                    add([(idx(0, i, t - 1), 1.0),
                         (idx(0, i, t), -1.0),
                         (idx(1, i, t), -ramp_down[i]),
                         (idx(3, i, t), -pmin[i])], -np.inf, 0.0)
                # Minimum up/down over the window that fits.
                up = int(min_up[i])
                if up > 1:
                    end = min(horizon, t + up)
                    add([(idx(1, i, k), 1.0)
                         for k in range(t, end)]
                        + [(idx(2, i, t), -(end - t))],
                        0.0, np.inf)
                down = int(min_down[i])
                if down > 1:
                    end = min(horizon, t + down)
                    add([(idx(1, i, k), -1.0)
                         for k in range(t, end)]
                        + [(idx(3, i, t), -(end - t))],
                        -(end - t), np.inf)
        from scipy.optimize import milp, LinearConstraint, Bounds
        from scipy.sparse import lil_matrix
        amat = lil_matrix((len(rows), nvar))
        for r, row in enumerate(rows):
            nz = np.nonzero(row)[0]
            amat[r, nz] = row[nz]
        res = milp(cvec, integrality=integrality,
                   bounds=Bounds(lb, ub),
                   constraints=LinearConstraint(
                       amat.tocsr(), np.array(lo_b),
                       np.array(hi_b)),
                   options={"time_limit": 60.0,
                            "mip_rel_gap": 1e-9})
        if res.x is None or res.status not in (0,):
            raise EvalError(
                "unitcommitment: برنامهٔ شدنی نیست؛ بار، ذخیره، "
                "شیب و زمان‌های کمینه با هم سازگار نیستند")
        x = res.x
        dispatch = np.array([[x[idx(0, i, t)]
                              for t in range(horizon)]
                             for i in range(n)])
        commit = np.array([[round(x[idx(1, i, t)])
                            for t in range(horizon)]
                           for i in range(n)], dtype=float)
        # Count starts from commitment transitions: a zero-cost
        # startup variable is not tight at the optimum.
        starts = np.zeros(n)
        for i in range(n):
            prev = init[i]
            for t in range(horizon):
                if commit[i, t] > prev:
                    starts[i] += 1
                prev = commit[i, t]
        dispatch = np.where(commit > 0, dispatch, 0.0)
        fuel = float(np.sum((qa[:, None] * dispatch ** 2
                             + qb[:, None] * dispatch
                             + qc[:, None]) * commit))
        start_cost = float(np.sum(startup * starts))
        row = {
            "dispatch": dispatch,
            "totalCost": num(fuel + start_cost),
            "fuelCost": num(fuel),
            "startupCost": num(start_cost),
            "starts": starts.reshape(1, -1),
            "energyPerUnit": dispatch.sum(axis=1).reshape(1, -1),
            "totalLoad": num(load.sum()),
        }
        info = StructArray(list(row.keys()), [[row]])
        return multi_out(it, [commit, info])

    return {
        "unitcommitment": (
            unitcommitment,
            "[u, info] = unitcommitment(gen, load, reserve)\n"
            "تعهد واحدهای حرارتی با برنامه‌ریزی عدد صحیح آمیخته "
            "(MILP): روشن/خاموش، راه‌اندازی، توزیع بار، کمینهٔ "
            "زمان روشن و خاموش ماندن، حد شیب و ذخیرهٔ اختیاری "
            "reserve (کسر بار). سطر gen یعنی [Pmin Pmax a b c "
            "هزینهٔ راه‌اندازی minUp minDown rampUp rampDown "
            "initStatus] با هزینهٔ سوخت aP^2+bP+c در ساعت و load "
            "بار MW هر ساعت است؛ واحد راه‌افتاده در ساعت نخست "
            "حداکثر Pmin می‌دهد و initStatus یعنی واحد کمینهٔ "
            "زمانش را در آن حالت گذرانده است. هزینهٔ درجهٔ دوم با "
            "چهار پاره‌خط بالای Pmin خطی می‌شود (با a=0 دقیق) و "
            "totalCost هزینهٔ واقعی درجهٔ دوم جواب است. u ماتریس "
            "تعهد واحد×ساعت و info توزیع بار، هزینه‌ها، شمار "
            "راه‌اندازی و انرژی هر واحد را می‌دهد.\n"
            "مثال: [u, info] = unitcommitment([50 150 0 10 0 "
            "500 2 1 1000 1000 0; 10 100 0 30 0 0 1 1 1000 1000 "
            "0], [60 120 60 120])",
            (-1, 2), "انرژی و محیط‌زیست"),
    }
