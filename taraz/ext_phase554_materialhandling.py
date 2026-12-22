"""Phase 554: materialhandling -- trips, distance, cost, time.

Directed quantities Q(i,j) moved over distances D(i,j) in loads of
a given capacity: trips = ceil(Q / capacity) elementwise.  Vehicles
return empty over the same distance, so travel distance is twice
the loaded distance; cost is per unit travel distance and time is
travel distance / speed (same distance and time units throughout).
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what):
        a = H["as_array"](v) if not isinstance(v, str) else None
        if a is None or not isinstance(a, np.ndarray) \
                or np.iscomplexobj(a) or a.size == 0 or a.ndim != 2:
            raise EvalError(
                f"materialhandling: {what} باید ماتریس حقیقی باشد")
        x = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(x)):
            raise EvalError(
                f"materialhandling: {what} باید متناهی باشد")
        return x

    def scalar(v, what):
        x = mat(v, what)
        if x.size != 1:
            raise EvalError(f"materialhandling: {what} اسکالر است")
        return float(x.ravel()[0])

    def materialhandling(it, a):
        if len(a) not in (3, 4, 5):
            raise EvalError(
                "materialhandling سه تا پنج ورودی می‌خواهد: "
                "[cost, info] = materialhandling(quantity, dist, "
                "capacity, unitCost, speed)")
        qty = mat(a[0], "مقدار جابه‌جایی")
        dist = mat(a[1], "فاصله‌ها")
        if qty.shape != dist.shape:
            raise EvalError(
                "materialhandling: quantity و dist هم‌اندازه‌اند")
        capacity = scalar(a[2], "ظرفیت هر بار")
        unit_cost = scalar(a[3], "هزینهٔ هر واحد فاصله") \
            if len(a) >= 4 else 1.0
        speed = scalar(a[4], "سرعت") if len(a) == 5 else None
        if np.any(qty < 0) or np.any(dist < 0):
            raise EvalError(
                "materialhandling: مقدار و فاصله منفی نمی‌شوند")
        if capacity <= 0 or unit_cost < 0:
            raise EvalError(
                "materialhandling: ظرفیت مثبت و هزینهٔ واحد نامنفی است")
        if speed is not None and speed <= 0:
            raise EvalError("materialhandling: سرعت مثبت است")
        if np.any((qty > 0) & (dist == 0)):
            raise EvalError(
                "materialhandling: جابه‌جایی با فاصلهٔ صفر ناسازگار است")

        trips = np.ceil(qty / capacity)
        loaded = float(np.sum(trips * dist))
        travel = 2.0 * loaded
        total_qty = float(np.sum(qty))
        total_trips = float(np.sum(trips))
        fields = ["trips", "totalTrips", "loadedDistance",
                  "travelDistance", "totalCost", "handlingTime",
                  "avgLoadUtilization", "totalQuantity"]
        row = {
            "trips": trips,
            "totalTrips": num(total_trips),
            "loadedDistance": num(loaded),
            "travelDistance": num(travel),
            "totalCost": num(travel * unit_cost),
            "handlingTime": num(travel / speed if speed
                                else float("nan")),
            "avgLoadUtilization": num(
                total_qty / (total_trips * capacity)
                if total_trips > 0 else 0.0),
            "totalQuantity": num(total_qty),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(travel * unit_cost), info])

    return {"materialhandling": (
        materialhandling,
        "[cost, info] = materialhandling(quantity, dist, capacity, "
        "unitCost, speed)\n"
        "جابه‌جایی مواد: quantity(i,j) مقدار جهت‌دار از i به j و "
        "dist(i,j) فاصلهٔ آن است؛ شمار سفر هر مسیر "
        "ceil(quantity/capacity) و وسیله خالی همان فاصله را برمی‌گردد، "
        "پس فاصلهٔ پیمایش دو برابر فاصلهٔ بار است. cost هزینهٔ کل با "
        "unitCost به ازای هر واحد فاصلهٔ پیمایش و info ماتریس سفرها، "
        "فاصلهٔ بار و پیمایش، زمان با speed و بهره‌برداری میانگین از "
        "ظرفیت را می‌دهد.\n"
        "مثال: [cost, info] = materialhandling([0 100; 50 0], "
        "[0 10; 10 0], 30, 2, 20)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
