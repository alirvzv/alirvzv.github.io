"""Phase 820: transit frequency setting.  Mohring's square-root
rule balances operator cost c*f*T (fleet f*T vehicles at cost c
per vehicle-hour, cycle time T hours) against passenger waiting
cost w*Q/(2f): f* = sqrt(w*Q/(2*c*T)).  A capacity floor
f >= Q/(K*loadFactor) overrides when it binds.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def pos(name, v, allow_zero=False):
        try:
            x = float(H["scalar"](v))
        except (EvalError, TypeError, ValueError):
            raise EvalError(f"transitfreq: {name} عدد است") \
                from None
        if not np.isfinite(x) or x < 0 or (x == 0
                                           and not allow_zero):
            kind = "نامنفی" if allow_zero else "مثبت"
            raise EvalError(f"transitfreq: {name} عدد {kind} است")
        return x

    def transitfreq(it, a):
        if not 6 <= len(a) <= 7:
            raise EvalError(
                "transitfreq شش یا هفت ورودی می‌خواهد: "
                "[freq, headway, info] = transitfreq(Q, K, "
                "loadFactor, c, w, T [, maxHeadway])")
        demand = pos("Q", a[0])
        capacity = pos("K", a[1])
        load_factor = pos("loadFactor", a[2])
        if load_factor > 1.0:
            raise EvalError(
                "transitfreq: loadFactor حداکثر ۱ است")
        veh_cost = pos("c", a[3])
        wait_value = pos("w", a[4], allow_zero=True)
        cycle = pos("T", a[5])
        f_mohring = math.sqrt(wait_value * demand
                              / (2.0 * veh_cost * cycle))
        f_capacity = demand / (capacity * load_factor)
        freq = max(f_mohring, f_capacity)
        binding = "capacity" if f_capacity >= f_mohring \
            else "mohring"
        if len(a) == 7:
            max_headway = pos("maxHeadway", a[6])
            f_policy = 60.0 / max_headway
            if f_policy > freq:
                freq = f_policy
                binding = "policy"
        headway = 60.0 / freq
        fleet = math.ceil(freq * cycle - 1e-12)
        operator = veh_cost * freq * cycle
        waiting = wait_value * demand / (2.0 * freq)
        fields = ["mohringFreq", "capacityFreq", "fleet",
                  "operatorCost", "waitingCost", "totalCost",
                  "loadFactorActual", "binding"]
        row = {
            "mohringFreq": np.array([[f_mohring]]),
            "capacityFreq": np.array([[f_capacity]]),
            "fleet": np.array([[float(fleet)]]),
            "operatorCost": np.array([[operator]]),
            "waitingCost": np.array([[waiting]]),
            "totalCost": np.array([[operator + waiting]]),
            "loadFactorActual": np.array(
                [[demand / (freq * capacity)]]),
            "binding": binding,
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [np.array([[freq]]),
                                   np.array([[headway]]), info])

    help_text = (
        "[freq, headway, info] = transitfreq(Q, K, loadFactor, "
        "c, w, T [, maxHeadway])\n"
        "تعیین بسامد حمل‌ونقل عمومی: Q تقاضا (مسافر بر ساعت)، K "
        "ظرفیت هر وسیله، loadFactor سقف ضریب بار مجاز، c هزینهٔ "
        "هر وسیله-ساعت، w ارزش زمان انتظار هر مسافر-ساعت و T "
        "زمان چرخهٔ رفت‌وبرگشت (ساعت) است. قاعدهٔ ریشهٔ دوم "
        "مورینگ هزینهٔ بهره‌بردار c*f*T را با هزینهٔ انتظار "
        "مسافر w*Q/(2f) متوازن می‌کند و f*=sqrt(w*Q/(2*c*T)) "
        "می‌دهد؛ کف ظرفیتی Q/(K*loadFactor) و سقف فاصلهٔ حرکت "
        "اختیاری maxHeadway (دقیقه) هرگاه بزرگ‌تر باشند همان‌ها "
        "حاکم‌اند. freq وسیله بر ساعت، headway دقیقه و info "
        "بسامد مورینگ و ظرفیتی، شمار ناوگان ceil(freq*T)، "
        "هزینه‌ها، ضریب بار واقعی و قید حاکم "
        "('mohring'/'capacity'/'policy') را می‌دهد.\n"
        "مثال: [freq, headway, info] = transitfreq(1000, 50, "
        "0.8, 100, 20, 1)")
    return {"transitfreq": (transitfreq, help_text, (-1, 3),
                            "جعبه‌ابزار مهندسی صنایع")}
