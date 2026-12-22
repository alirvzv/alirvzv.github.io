"""Phase 547: kanban -- kanban card count and CONWIP cap.

Cards N = ceil(D * L * (1 + S) / C) with demand rate D, replenishment
lead time L, container quantity C and safety factor S.  The optional
target flow time gives the CONWIP WIP cap by Little's law,
cap = ceil(D * flowTime), in the same time unit as D and L.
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
            raise EvalError(f"kanban: {what} باید اسکالر حقیقی باشد")
        x = float(np.asarray(a, dtype=float).ravel()[0])
        if not math.isfinite(x):
            raise EvalError(f"kanban: {what} باید متناهی باشد")
        return x

    def kanban(it, a):
        if len(a) not in (4, 5):
            raise EvalError(
                "kanban چهار یا پنج ورودی می‌خواهد: "
                "[cards, info] = kanban(demandRate, leadTime, "
                "containerQty, safetyFactor, flowTime)")
        demand = scalar(a[0], "نرخ تقاضا")
        lead = scalar(a[1], "زمان تأمین")
        container = scalar(a[2], "مقدار هر ظرف")
        safety = scalar(a[3], "ضریب ایمنی")
        flow = scalar(a[4], "زمان جریان هدف") if len(a) == 5 else None
        if demand <= 0 or lead <= 0 or container <= 0:
            raise EvalError(
                "kanban: نرخ تقاضا، زمان تأمین و مقدار ظرف مثبت‌اند")
        if safety < 0:
            raise EvalError("kanban: ضریب ایمنی نمی‌تواند منفی باشد")
        if flow is not None and flow <= 0:
            raise EvalError("kanban: زمان جریان هدف مثبت است")

        demand_lead = demand * lead
        reorder = demand_lead * (1.0 + safety)
        cards = int(math.ceil(reorder / container - 1e-12))
        max_inv = cards * container
        conwip = int(math.ceil(demand * flow - 1e-12)) \
            if flow is not None else max_inv
        fields = ["cards", "maxInventory", "reorderPoint",
                  "safetyStock", "demandDuringLead", "conwipCap",
                  "avgInventoryApprox"]
        row = {
            "cards": num(cards),
            "maxInventory": num(max_inv),
            "reorderPoint": num(reorder),
            "safetyStock": num(demand_lead * safety),
            "demandDuringLead": num(demand_lead),
            "conwipCap": num(conwip),
            # Cycle stock averages half the kanban loop quantity
            # above the safety stock (standard sawtooth approx).
            "avgInventoryApprox": num(demand_lead * safety
                                      + max_inv / 2.0),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(cards), info])

    return {"kanban": (
        kanban,
        "[cards, info] = kanban(demandRate, leadTime, containerQty, "
        "safetyFactor, flowTime)\n"
        "شمار کارت کانبان N = ceil(D*L*(1+S)/C) با نرخ تقاضا D، زمان "
        "تأمین L، مقدار هر ظرف C و ضریب ایمنی S؛ info بیشینهٔ موجودی، "
        "نقطهٔ سفارش، موجودی ایمنی و میانگین تقریبی موجودی را می‌دهد "
        "و با دادن flowTime سقف WIP در CONWIP از قانون لیتل "
        "ceil(D*flowTime) حساب می‌شود. واحد زمان D و L و flowTime "
        "یکی باشد.\n"
        "مثال: [cards, info] = kanban(100, 2, 20, 0.1, 3)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
