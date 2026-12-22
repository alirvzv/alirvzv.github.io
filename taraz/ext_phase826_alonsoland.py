"""Phase 826: Alonso bid-rent model of urban land use.
Cobb-Douglas utility U = z^(1-alpha) * q^alpha over composite
good z and lot size q, budget z + R*q = y - tau*d at distance d
from the centre.  Bid rent for utility level u is
R(d) = [K*(y-tau*d)/u]^(1/alpha), K = alpha^alpha (1-alpha)^
(1-alpha); lot size q = alpha*(y-tau*d)/R and density 1/q.
The city edge is where bid rent falls to the agricultural rent.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def alonsoland(it, a):
        if len(a) != 6:
            raise EvalError(
                "alonsoland شش ورودی می‌خواهد: "
                "[rent, info] = alonsoland(y, tau, u, alpha, "
                "rentAgri, d)")
        names = ("y", "tau", "u", "alpha", "rentAgri")
        vals = []
        for name, v in zip(names, a[:5]):
            try:
                vals.append(float(H["scalar"](v)))
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    f"alonsoland: {name} عدد است") from None
        income, tau, utility, alpha, rent_agri = vals
        if not all(np.isfinite(vals)):
            raise EvalError("alonsoland: همهٔ ورودی‌ها متناهی‌اند")
        if income <= 0 or utility <= 0:
            raise EvalError(
                "alonsoland: درآمد y و سطح مطلوبیت u مثبت‌اند")
        if tau < 0 or rent_agri < 0:
            raise EvalError(
                "alonsoland: هزینهٔ سفر tau و اجارهٔ کشاورزی "
                "نامنفی‌اند")
        if not 0.0 < alpha < 1.0:
            raise EvalError(
                "alonsoland: alpha سهم مسکن در مخارج، میان ۰ و "
                "۱ است")
        try:
            dist = np.asarray(H["as_array"](a[5]),
                              dtype=float).ravel()
        except (EvalError, TypeError, ValueError):
            raise EvalError("alonsoland: d باید عددی باشد") \
                from None
        if dist.size == 0 or not np.all(np.isfinite(dist)) \
                or np.any(dist < 0):
            raise EvalError(
                "alonsoland: d بردار فاصله‌های نامنفی از مرکز "
                "است")
        k_const = alpha ** alpha * (1.0 - alpha) ** (1.0 - alpha)
        net = income - tau * dist
        rent = np.zeros_like(dist)
        lot = np.zeros_like(dist)
        density = np.zeros_like(dist)
        gradient = np.zeros_like(dist)
        inside = net > 0
        rent[inside] = (k_const * net[inside]
                        / utility) ** (1.0 / alpha)
        lot[inside] = alpha * net[inside] / rent[inside]
        density[inside] = 1.0 / lot[inside]
        gradient[inside] = (-tau * rent[inside]
                            / (alpha * net[inside]))
        # City edge: R(d) = rentAgri, or income exhausted.
        if tau > 0:
            if rent_agri > 0:
                net_edge = (utility * rent_agri ** alpha
                            / k_const)
                edge = (income - net_edge) / tau
            else:
                edge = income / tau
            edge = max(edge, 0.0)
        else:
            edge = np.inf
        fields = ["lotSize", "density", "gradient", "cityEdge",
                  "insideCity"]
        row = {
            "lotSize": np.array([lot]),
            "density": np.array([density]),
            "gradient": np.array([gradient]),
            "cityEdge": np.array([[edge]]),
            "insideCity": np.array(
                [(dist <= edge).astype(float)]),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [np.array([rent]), info])

    help_text = (
        "[rent, info] = alonsoland(y, tau, u, alpha, rentAgri, "
        "d)\n"
        "مدل اجارهٔ پیشنهادی آلونسو برای کاربری زمین شهری: "
        "خانوار با درآمد y، هزینهٔ سفر tau به ازای هر واحد "
        "فاصله از مرکز، مطلوبیت کاب–داگلاس با سهم مسکن alpha و "
        "سطح مطلوبیت u، در فاصلهٔ d اجارهٔ "
        "R(d)=[K*(y-tau*d)/u]^(1/alpha) را پیشنهاد می‌دهد که "
        "K=alpha^alpha*(1-alpha)^(1-alpha) است؛ اجاره با فاصله "
        "کاهش می‌یابد و اندازهٔ قطعه alpha*(y-tau*d)/R و تراکم "
        "وارون آن است. rentAgri اجارهٔ کشاورزی بیرون شهر است و "
        "مرز شهر جایی است که اجارهٔ پیشنهادی به آن برسد. info "
        "اندازهٔ قطعه، تراکم، شیب اجاره dR/dd، فاصلهٔ مرز شهر و "
        "درون‌شهری بودن هر d را می‌دهد؛ جایی که درآمد پس از سفر "
        "نماند اجاره صفر است.\n"
        "مثال: [rent, info] = alonsoland(100, 2, 10, 0.5, 1, "
        "[0 10 20])")
    return {"alonsoland": (alonsoland, help_text, (6, 2),
                           "جعبه‌ابزار مهندسی صنایع")}
