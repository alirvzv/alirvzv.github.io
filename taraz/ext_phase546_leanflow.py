"""Phase 546: leanflow -- takt time and lean line flow analysis.

Takt = available minutes per day / demand per day.  From the station
cycle times: operators needed = ceil(total work content / takt),
bottleneck capacity, balance efficiency against the takt-paced crew,
per-station load versus takt, and (with WIP given) flow/lead time by
Little's law, lead = WIP / throughput rate.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def scalar(v, what):
        a = H["as_array"](v) if not isinstance(v, str) else None
        if a is None or not isinstance(a, np.ndarray) or a.size != 1 \
                or np.iscomplexobj(a):
            raise EvalError(f"leanflow: {what} باید اسکالر حقیقی باشد")
        x = float(np.asarray(a, dtype=float).ravel()[0])
        if not math.isfinite(x):
            raise EvalError(f"leanflow: {what} باید متناهی باشد")
        return x

    def vec(v, what):
        a = H["as_array"](v) if not isinstance(v, str) else None
        if a is None or not isinstance(a, np.ndarray) \
                or np.iscomplexobj(a) or a.size == 0 \
                or min(a.shape) != 1:
            raise EvalError(f"leanflow: {what} باید بردار حقیقی باشد")
        x = np.asarray(a, dtype=float).ravel()
        if not np.all(np.isfinite(x)):
            raise EvalError(f"leanflow: {what} باید متناهی باشد")
        return x

    def leanflow(it, a):
        if len(a) not in (3, 4):
            raise EvalError(
                "leanflow سه یا چهار ورودی می‌خواهد: "
                "[takt, info] = leanflow(demandPerDay, availMin, "
                "cycleTimes, wip)")
        demand = scalar(a[0], "تقاضای روزانه")
        avail = scalar(a[1], "دقایق در دسترس روزانه")
        cycles = vec(a[2], "زمان چرخهٔ ایستگاه‌ها")
        wip = scalar(a[3], "WIP") if len(a) == 4 else None
        if demand <= 0 or avail <= 0:
            raise EvalError("leanflow: تقاضا و زمان در دسترس مثبت‌اند")
        if np.any(cycles <= 0):
            raise EvalError("leanflow: زمان چرخهٔ هر ایستگاه مثبت است")
        if wip is not None and wip < 0:
            raise EvalError("leanflow: WIP نمی‌تواند منفی باشد")

        takt = avail / demand
        total = float(np.sum(cycles))
        operators = int(math.ceil(total / takt - 1e-12))
        bottleneck = int(np.argmax(cycles)) + 1
        bottleneck_time = float(np.max(cycles))
        capacity = avail / bottleneck_time
        efficiency = total / (operators * takt)
        # Little's law at the demand rate (units per minute).
        flow_time = wip / (demand / avail) if wip is not None \
            else float("nan")
        fields = ["taktMin", "totalWorkContentMin", "operatorsNeeded",
                  "bottleneckIndex", "bottleneckMin", "capacityPerDay",
                  "balanceEfficiency", "stationLoads",
                  "meetsDemand", "flowTimeMin", "pitchMin"]
        row = {
            "taktMin": num(takt),
            "totalWorkContentMin": num(total),
            "operatorsNeeded": num(operators),
            "bottleneckIndex": num(bottleneck),
            "bottleneckMin": num(bottleneck_time),
            "capacityPerDay": num(capacity),
            "balanceEfficiency": num(efficiency),
            "stationLoads": (cycles / takt).reshape(1, -1),
            "meetsDemand": H["logical_scalar"](capacity >= demand),
            "flowTimeMin": num(flow_time),
            # Pitch for a pack of one unit is the takt itself; kept
            # explicit so heijunka pitch = takt * pack size is clear.
            "pitchMin": num(takt),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(takt), info])

    return {"leanflow": (
        leanflow,
        "[takt, info] = leanflow(demandPerDay, availMin, cycleTimes, wip)\n"
        "جریان ناب و زمان تاکت: تاکت = دقایق در دسترس روزانه تقسیم بر "
        "تقاضای روزانه (دقیقه بر واحد). info محتوای کاری کل، شمار "
        "اپراتور لازم ceil(محتوا/takt)، گلوگاه و ظرفیت روزانهٔ آن، "
        "بهره‌وری بالانس نسبت به تاکت، بار هر ایستگاه نسبت به تاکت و "
        "با دادن wip زمان جریان از قانون لیتل را می‌دهد.\n"
        "مثال: [takt, info] = leanflow(480, 450, [0.8 0.9 0.7], 100)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
