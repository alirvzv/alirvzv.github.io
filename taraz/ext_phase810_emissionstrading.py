"""Phase 810: emissionstrading -- cap-and-trade equilibrium.

Firms have baseline emissions and marginal abatement cost
MAC_i(q) = a_i + b_i q for abatement q (mac rows [a b], b > 0).
The permit price clears the cap: total abatement equals
sum(baseline) - cap, each firm abates clamp((p - a_i)/b_i, 0,
baseline_i), and p is found by bisection (p = 0 when win-win
abatement with a_i < 0 already meets the cap).  Abatement cost
integrates the MAC curve; an optional initial allocation gives
net permit positions; the proportional command-and-control cost
of the same cap is reported for comparison.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def emissionstrading(it, a):
        if not 3 <= len(a) <= 4:
            raise EvalError(
                "emissionstrading سه یا چهار ورودی می‌خواهد: "
                "[abatement, info] = emissionstrading(baseline, "
                "mac, cap, allocation)")
        try:
            baseline = np.asarray(H["as_array"](a[0]), dtype=float)
            mac = np.asarray(H["as_array"](a[1]), dtype=float)
            cap = float(H["scalar"](a[2]))
        except (EvalError, TypeError, ValueError):
            raise EvalError("emissionstrading: ورودی‌ها عددی‌اند") \
                from None
        if baseline.size == 0 or min(baseline.shape) != 1 \
                or not np.all(np.isfinite(baseline)) \
                or np.any(baseline < 0):
            raise EvalError("emissionstrading: baseline بردار "
                            "نشر پایهٔ نامنفی هر بنگاه است")
        baseline = baseline.ravel()
        n = len(baseline)
        if mac.shape != (n, 2) or not np.all(np.isfinite(mac)):
            raise EvalError(
                "emissionstrading: mac ماتریس [a b] هر بنگاه است "
                "با MAC = a + b*q")
        if np.any(mac[:, 1] <= 0):
            raise EvalError("emissionstrading: شیب MAC (b) باید "
                            "مثبت باشد")
        if not math.isfinite(cap) or cap < 0:
            raise EvalError("emissionstrading: سقف نشر cap "
                            "نامنفی است")
        allocation = None
        if len(a) == 4:
            try:
                allocation = np.asarray(H["as_array"](a[3]),
                                        dtype=float)
            except (EvalError, TypeError, ValueError):
                raise EvalError("emissionstrading: allocation "
                                "بردار عددی است") from None
            if allocation.size != n \
                    or min(allocation.shape) != 1 \
                    or not np.all(np.isfinite(allocation)) \
                    or np.any(allocation < 0):
                raise EvalError(
                    "emissionstrading: allocation تخصیص آغازین "
                    "مجوز هر بنگاه، هم‌طول baseline و نامنفی است")
            allocation = allocation.ravel()
        ma, mb = mac[:, 0], mac[:, 1]
        required = baseline.sum() - cap

        def abatement_at(price):
            return np.clip((price - ma) / mb, 0.0, baseline)

        if required <= 0 or abatement_at(0.0).sum() >= required:
            price = 0.0
        else:
            lo, hi = 0.0, float(np.max(ma + mb * baseline))
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if abatement_at(mid).sum() < required:
                    lo = mid
                else:
                    hi = mid
            price = 0.5 * (lo + hi)
        q = abatement_at(price)
        q = np.where(baseline - q < 1e-9, baseline, q)
        q = np.where(q < 1e-12, 0.0, q)
        emissions = baseline - q
        cost = ma * q + 0.5 * mb * q ** 2
        if allocation is None:
            net = np.zeros(n)
            permit_cost = np.zeros(n)
        else:
            net = emissions - allocation
            permit_cost = price * net
        if required > 0 and baseline.sum() > 0:
            q_cac = np.clip(required * baseline / baseline.sum(),
                            0.0, baseline)
        else:
            q_cac = np.zeros(n)
        cac_cost = float(np.sum(ma * q_cac
                                + 0.5 * mb * q_cac ** 2))
        row = {
            "permitPrice": num(price),
            "emissions": emissions.reshape(1, -1),
            "abatementCost": cost.reshape(1, -1),
            "totalAbatementCost": num(cost.sum()),
            "totalEmissions": num(emissions.sum()),
            "marginalCosts": (ma + mb * q).reshape(1, -1),
            "netPosition": net.reshape(1, -1),
            "permitCost": permit_cost.reshape(1, -1),
            "commandControlCost": num(cac_cost),
            "savingsVsCommandControl": num(cac_cost - cost.sum()),
        }
        info = StructArray(list(row.keys()), [[row]])
        return multi_out(it, [q.reshape(-1, 1), info])

    return {
        "emissionstrading": (
            emissionstrading,
            "[abatement, info] = emissionstrading(baseline, mac, "
            "cap, allocation)\n"
            "تعادل تجارت نشر (سقف و تجارت): baseline نشر پایهٔ هر "
            "بنگاه و mac سطرهای [a b] با هزینهٔ حاشیه‌ای کاهش "
            "MAC = a + b*q است؛ قیمت مجوز بازار را تسویه می‌کند "
            "تا کاهش کل برابر مجموع پایه منهای cap شود و هر بنگاه "
            "تا جایی کاهش می‌دهد که MAC به قیمت برسد (کاهش "
            "سودآور با a منفی حتی با قیمت صفر انجام می‌شود). "
            "allocation تخصیص آغازین اختیاری مجوزهاست. abatement "
            "کاهش هر بنگاه (ستونی) و info قیمت مجوز، نشر و هزینهٔ "
            "کاهش هر بنگاه، موقعیت خالص و هزینهٔ مجوز و هزینهٔ "
            "دستوریِ کاهش متناسب برای مقایسه را می‌دهد.\n"
            "مثال: [abatement, info] = emissionstrading([100 "
            "100], [0 1; 0 2], 150)",
            (-1, 2), "انرژی و محیط‌زیست"),
    }
