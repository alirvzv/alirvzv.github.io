"""Phase 488: periodic-review (R, Q) policy, jointly optimised.

Demand per period Normal(mu, sigma^2); inventory position is reviewed
every T periods and an order of size Q is placed when it falls to R
or below.  Protection interval is L + T, so with safety factor z,

    R = mu*(L+T) + z*sigma*sqrt(L+T),
    cost/period = K*mu/Q + h*(Q/2 + z*sigma*sqrt(L+T))
                  + p*(mu/Q)*sigma*sqrt(L+T)*L(z),

L(z) the standard Normal loss function.  Joint optimum by the
classical fixed-point iteration: given Q, 1-Phi(z) = h*Q/(p*mu);
given z, Q = sqrt(2*mu*(K + p*E[shortage/cycle])/h).  sigma = 0
collapses exactly to EOQ with R = mu*(L+T).
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def rqpolicy(it, a):
        if len(a) != 7:
            raise EvalError(
                "rqpolicy هفت ورودی می‌خواهد: [R, Q, cost, info] = "
                "rqpolicy(mu, sigma, lead, review, K, h, p)")
        from scipy.stats import norm
        try:
            mu, sigma, lead, review, K, h, p = (
                float(H["scalar"](x)) for x in a)
        except EvalError:
            raise EvalError("rqpolicy: هر هفت ورودی باید اسکالر باشند") from None
        for name, v in (("mu", mu), ("sigma", sigma), ("lead", lead),
                        ("review", review), ("K", K), ("h", h), ("p", p)):
            if not math.isfinite(v):
                raise EvalError(f"rqpolicy: {name} باید متناهی باشد")
        if mu <= 0:
            raise EvalError("rqpolicy: mu نرخ تقاضا و مثبت است")
        if sigma < 0 or lead < 0 or review < 0:
            raise EvalError(
                "rqpolicy: sigma و lead و review نامنفی‌اند")
        if K < 0 or h <= 0 or p <= 0:
            raise EvalError(
                "rqpolicy: K نامنفی و h و p باید مثبت باشند")

        prot = lead + review
        sd = sigma * math.sqrt(prot)
        if sd == 0:
            Q = math.sqrt(2.0 * K * mu / h) if K > 0 else 0.0
            z = 0.0
            shortage = 0.0
        else:
            Q = math.sqrt(2.0 * K * mu / h) if K > 0 else mu
            Q = max(Q, 1e-9)
            z = 0.0
            for _ in range(500):
                tail = h * Q / (p * mu)
                z_new = float(norm.ppf(1.0 - min(max(tail, 1e-15),
                                                 1.0 - 1e-15)))
                shortage = sd * float(norm.pdf(z_new)
                                      - z_new * (1 - norm.cdf(z_new)))
                Q_new = math.sqrt(2.0 * mu * (K + p * shortage) / h)
                if abs(Q_new - Q) < 1e-12 * max(1.0, Q) and \
                        abs(z_new - z) < 1e-12:
                    Q, z = Q_new, z_new
                    break
                Q, z = Q_new, z_new
            shortage = sd * float(norm.pdf(z) - z * (1 - norm.cdf(z)))
        R = mu * prot + z * sd
        safety = z * sd
        avg_inv = Q / 2.0 + safety
        order_cost = K * mu / Q if Q > 0 else 0.0
        hold_cost = h * avg_inv
        short_cost = p * mu / Q * shortage if Q > 0 else 0.0
        cost = order_cost + hold_cost + short_cost
        fill = 1.0 - shortage / Q if Q > 0 else 1.0
        info = H["StructArray"](
            ["z", "safetyStock", "protection", "expShortageCycle",
             "fillRate", "cycleService", "ordersPerPeriod", "avgInventory",
             "orderCost", "holdingCost", "shortageCost"],
            [[{"z": np.array([[z]]),
               "safetyStock": np.array([[safety]]),
               "protection": np.array([[prot]]),
               "expShortageCycle": np.array([[shortage]]),
               "fillRate": np.array([[min(1.0, max(0.0, fill))]]),
               "cycleService": np.array([[float(norm.cdf(z))
                                          if sd > 0 else 1.0]]),
               "ordersPerPeriod": np.array([[mu / Q if Q > 0 else 0.0]]),
               "avgInventory": np.array([[avg_inv]]),
               "orderCost": np.array([[order_cost]]),
               "holdingCost": np.array([[hold_cost]]),
               "shortageCost": np.array([[short_cost]])}]])
        return H["multi_out"](it, [np.array([[R]]), np.array([[Q]]),
                                   np.array([[cost]]), info])

    help_text = (
        "[R, Q, cost, info] = rqpolicy(mu, sigma, lead, review, K, h, p)\n"
        "سیاست (R,Q) با مرور دوره‌ای: تقاضای هر دوره نرمال با میانگین mu "
        "و انحراف sigma است، وضعیت موجودی هر review دوره بازبینی می‌شود "
        "و چون به R یا پایین‌تر برسد سفارش Q داده می‌شود؛ بازهٔ حفاظت "
        "lead+review است. R و Q با هم بهینه می‌شوند: هزینهٔ سفارش K، "
        "نگهداری h و کمبود p هر واحد است و تکرار نقطهٔ ثابت کلاسیک "
        "1-Phi(z)=h*Q/(p*mu) و Q=sqrt(2*mu*(K+p*E[shortage])/h) را حل "
        "می‌کند. sigma=0 دقیقاً به EOQ فرو می‌کاهد. info ضریب ایمنی z، "
        "موجودی ایمنی، کمبود مورد انتظار هر چرخه، نرخ پرشدن، سطح خدمت "
        "چرخه و تفکیک هزینه‌ها را دارد. خروجی تکی همان R است.\n"
        "مثال: [R, Q, cost, info] = rqpolicy(100, 20, 2, 1, 50, 1, 10)")
    return {"rqpolicy": (rqpolicy, help_text, (7, 4),
                         "جعبه‌ابزار مهندسی صنایع")}
