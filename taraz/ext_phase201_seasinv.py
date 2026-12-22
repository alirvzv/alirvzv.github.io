"""Phase 201: seasonal-demand inventory with dynamic reorder points."""
import math
from statistics import NormalDist


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _num(v, what):
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or np.iscomplexobj(a):
            raise EvalError(f"seasinv: {what} باید ماتریس عددی حقیقی باشد")
        a = np.asarray(a, dtype=float)
        if a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"seasinv: {what} نباید خالی یا شامل NaN/Inf باشد")
        return a

    def _scalar(v, what):
        a = _num(v, what)
        if a.size != 1:
            raise EvalError(f"seasinv: {what} باید اسکالر باشد")
        return float(a.ravel()[0])

    def seasinv(it, a):
        if not 2 <= len(a) <= 4:
            raise EvalError(
                "seasinv دو تا چهار ورودی می‌خواهد: "
                "[plan, rop, qty] = seasinv(demand, lead, service, initInv)")
        demand = _num(a[0], "demand")
        if demand.ndim != 2:
            raise EvalError("seasinv: demand باید بردار یا ماتریس دوبعدی باشد")
        # A vector is one seasonal cycle; a matrix holds one cycle per
        # row, so column means are the forecast and column spreads are
        # the per-season demand standard deviations.
        if demand.shape[0] == 1 or demand.shape[1] == 1:
            cycles = demand.reshape(1, -1)
        else:
            cycles = demand
        if np.any(cycles < 0):
            raise EvalError("seasinv: تقاضا نمی‌تواند منفی باشد")
        n = cycles.shape[1]
        forecast = cycles.mean(axis=0)
        if cycles.shape[0] > 1:
            sigma = cycles.std(axis=0, ddof=1)
        else:
            sigma = np.zeros(n)
        lead_f = _scalar(a[1], "lead")
        if lead_f != int(lead_f) or not 0 <= lead_f <= 10000:
            raise EvalError("seasinv: lead باید عدد صحیح نامنفی (دوره) باشد")
        lead = int(lead_f)
        service = _scalar(a[2], "service") if len(a) >= 3 else 0.95
        if not 0.0 < service < 1.0:
            raise EvalError("seasinv: service باید میان 0 و 1 باشد")
        init = _scalar(a[3], "initInv") if len(a) >= 4 else 0.0
        if init < 0:
            raise EvalError("seasinv: initInv نمی‌تواند منفی باشد")
        z = NormalDist().inv_cdf(service)

        def window(start, length):
            """Mean/variance of demand over `length` periods from start."""
            if length == 0:
                return 0.0, 0.0
            idx = [(start + k) % n for k in range(length)]
            return float(forecast[idx].sum()), float((sigma[idx] ** 2).sum())

        rop = np.zeros(n)
        order_up_to = np.zeros(n)
        for t in range(n):
            mean_l, var_l = window(t, lead)
            rop[t] = mean_l + z * math.sqrt(var_l)
            # Periodic review (one period) on top of the lead time.
            mean_lr, var_lr = window(t, lead + 1)
            order_up_to[t] = mean_lr + z * math.sqrt(var_lr)

        # One-cycle simulation: receipts at period start, then order,
        # then demand. Negative ending stock is a backlog carried over.
        on_hand = init
        pipeline = {}  # arrival period index -> quantity
        qty = np.zeros(n)
        ending = np.zeros(n)
        shortage = np.zeros(n)
        for t in range(n):
            on_hand += pipeline.pop(t, 0.0)
            in_pipeline = sum(pipeline.values())
            position = on_hand + in_pipeline
            q = max(0.0, order_up_to[t] - position)
            qty[t] = q
            if q > 0:
                if lead == 0:
                    on_hand += q
                else:
                    pipeline[t + lead] = pipeline.get(t + lead, 0.0) + q
            on_hand -= forecast[t]
            ending[t] = on_hand
            shortage[t] = max(0.0, -on_hand)
        plan = np.column_stack([
            np.arange(1, n + 1, dtype=float), forecast, rop,
            order_up_to, qty, ending, shortage])
        return H["multi_out"](it, [
            plan, rop.reshape(-1, 1), qty.reshape(-1, 1)])

    help_text = (
        "[plan, rop, qty] = seasinv(demand, lead, service, initInv)\n"
        "موجودی با تقاضای فصلی: demand بردار یک چرخه یا ماتریسی با یک چرخه در هر سطر است؛ "
        "میانگین ستون‌ها پیش‌بینی هر فصل و انحراف معیار ستون‌ها نوسان آن فصل است. "
        "نقطهٔ سفارش هر دوره پویاست: تقاضای مورد انتظار در lead دورهٔ آینده به‌علاوهٔ "
        "موجودی اطمینان z(service) در ریشهٔ مجموع واریانس همان پنجره. سیاست مرور دوره‌ای "
        "با سطح سفارش تا پوشش lead+1 دوره شبیه‌سازی می‌شود و plan ستون‌های "
        "[دوره، پیش‌بینی، نقطهٔ سفارش، سطح سفارش، مقدار سفارش، موجودی پایان، کمبود] را دارد. "
        "service پیش‌فرض 0.95 و initInv پیش‌فرض 0 است.\n"
        "مثال: [plan, rop, qty] = seasinv([10 20 10 20], 1, 0.5, 30);")
    return {"seasinv": (seasinv, help_text, (-1, 3),
                        "جعبه‌ابزار مهندسی صنایع")}
