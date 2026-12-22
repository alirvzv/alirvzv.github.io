"""Phase 450: Nagel-Schreckenberg cellular traffic on a ring road.

Parallel update, in order: accelerate by 1 up to vmax, brake to the
gap ahead, random slowing with probability p, then move.  Positions
are 1-based cells; cars keep their order and cannot overtake.  The
fundamental-diagram point (density, flow = density * mean speed) is
reported with the full position trajectory.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"trafficsim: {what} باید عددی باشد") \
                from None
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"trafficsim: {what} ماتریس عددی ناتهی و "
                            "متناهی است")
        return a

    def sc(v, what):
        a = mat(v, what)
        if a.size != 1:
            raise EvalError(f"trafficsim: {what} اسکالر است")
        return float(a.ravel()[0])

    def trafficsim(it, a):
        if not 2 <= len(a) <= 6:
            raise EvalError("trafficsim دو تا شش ورودی می‌خواهد: "
                            "[pos, info] = trafficsim(nCells, cars, "
                            "vmax, pSlow, steps, seed)")
        L = sc(a[0], "nCells")
        if L < 2 or L != int(L) or L > 1000000:
            raise EvalError("trafficsim: nCells عدد صحیح دست‌کم 2 است")
        L = int(L)
        cars = mat(a[1], "cars")
        if cars.size == 1:
            count = cars.ravel()[0]
            if count < 1 or count != int(count) or count > L:
                raise EvalError("trafficsim: شمار خودرو عدد صحیح میان "
                                "1 و nCells است")
            count = int(count)
            pos = (np.arange(count) * L // count).astype(int)
        else:
            if min(cars.shape) != 1:
                raise EvalError("trafficsim: cars شمار خودرو یا بردار "
                                "موقعیت آغازین (از 1) است")
            p0 = cars.ravel()
            if np.any(p0 < 1) or np.any(p0 > L) \
                    or np.any(p0 != np.floor(p0)):
                raise EvalError("trafficsim: موقعیت خودرو عدد صحیح "
                                "میان 1 و nCells است")
            if len(np.unique(p0)) != len(p0):
                raise EvalError("trafficsim: دو خودرو در یک سلول "
                                "نمی‌نشینند")
            pos = np.sort(p0.astype(int) - 1)
            count = len(pos)
        vmax = sc(a[2], "vmax") if len(a) >= 3 else 5.0
        p_slow = sc(a[3], "pSlow") if len(a) >= 4 else 0.3
        steps = sc(a[4], "steps") if len(a) >= 5 else 100.0
        seed = sc(a[5], "seed") if len(a) >= 6 else 1.0
        if vmax < 1 or vmax != int(vmax):
            raise EvalError("trafficsim: vmax عدد صحیح مثبت است")
        vmax = int(vmax)
        if not 0 <= p_slow <= 1:
            raise EvalError("trafficsim: pSlow احتمال میان 0 و 1 است")
        if steps < 1 or steps != int(steps) or steps > 100000:
            raise EvalError("trafficsim: steps عدد صحیح میان 1 و "
                            "100000 است")
        steps = int(steps)
        if seed < 0 or seed != int(seed):
            raise EvalError("trafficsim: seed عدد صحیح نامنفی است")
        rng = np.random.default_rng(int(seed))

        speed = np.zeros(count, dtype=int)
        traj = np.zeros((steps + 1, count), dtype=int)
        traj[0] = pos + 1
        total_dist = 0
        jam_steps = 0
        for s in range(steps):
            nxt = np.roll(pos, -1)
            gap = (nxt - pos - 1) % L
            if count == 1:
                gap = np.array([L - 1])
            speed = np.minimum(np.minimum(speed + 1, vmax), gap)
            if p_slow > 0:
                slow = (rng.random(count) < p_slow) & (speed > 0)
                speed = speed - slow.astype(int)
            pos = (pos + speed) % L
            total_dist += int(np.sum(speed))
            jam_steps += int(np.sum(speed == 0))
            traj[s + 1] = pos + 1
        mean_speed = total_dist / (count * steps)
        density = count / L
        fields = ["density", "meanSpeed", "flow", "totalDistance",
                  "jamFraction", "finalSpeeds", "trajectory", "cars"]
        row = {
            "density": num(density),
            "meanSpeed": num(mean_speed),
            "flow": num(density * mean_speed),
            "totalDistance": num(total_dist),
            "jamFraction": num(jam_steps / (count * steps)),
            "finalSpeeds": speed.reshape(1, -1).astype(float),
            "trajectory": traj.astype(float),
            "cars": num(count),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [(pos + 1).reshape(1, -1)
                                   .astype(float), info])

    return {"trafficsim": (
        trafficsim,
        "[pos, info] = trafficsim(nCells, cars, vmax, pSlow, steps, "
        "seed)\n"
        "ترافیک سلولی ناگل-شرکنبرگ روی جادهٔ حلقه‌ای: در هر گام، خودرو "
        "یک واحد شتاب می‌گیرد (تا vmax)، تا فاصلهٔ خودروی جلو ترمز "
        "می‌کند، با احتمال pSlow یک واحد کند می‌شود و سپس حرکت "
        "می‌کند؛ سبقت نیست و ترتیب خودروها می‌ماند. cars شمار خودرو "
        "(چیدمان یکنواخت) یا بردار موقعیت آغازین از 1 است. pos موقعیت "
        "پایانی و info چگالی، سرعت میانگین، جریان (چگالی×سرعت، نقطهٔ "
        "نمودار بنیادی)، سهم گام‌های ایستاده، سرعت پایانی و مسیر کامل "
        "موقعیت‌ها را می‌دهد.\n"
        "مثال: [pos, info] = trafficsim(10, [1 4], 2, 0, 3)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
