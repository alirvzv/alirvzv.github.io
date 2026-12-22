"""Phase 267: unit conversion (unitconv).

Length, mass, temperature and pressure, vectorised over the input
matrix.  Linear units convert through their SI base (metre, kilogram,
pascal) with exact definition factors where they exist (inch = 25.4
mm, pound = 0.45359237 kg, atmosphere = 101325 Pa).  Temperature is
affine through kelvin and inputs below absolute zero are an error.
Unit names are case-insensitive; common aliases are accepted.
"""

# unit -> (category, factor to SI base)
_LINEAR = {
    # length, base metre
    "mm": ("length", 1e-3), "cm": ("length", 1e-2),
    "m": ("length", 1.0), "km": ("length", 1e3),
    "in": ("length", 0.0254), "inch": ("length", 0.0254),
    "ft": ("length", 0.3048), "foot": ("length", 0.3048),
    "feet": ("length", 0.3048), "yd": ("length", 0.9144),
    "yard": ("length", 0.9144), "mi": ("length", 1609.344),
    "mile": ("length", 1609.344), "nmi": ("length", 1852.0),
    # mass, base kilogram
    "mg": ("mass", 1e-6), "g": ("mass", 1e-3), "kg": ("mass", 1.0),
    "t": ("mass", 1e3), "tonne": ("mass", 1e3),
    "oz": ("mass", 0.028349523125), "lb": ("mass", 0.45359237),
    "pound": ("mass", 0.45359237),
    # pressure, base pascal
    "pa": ("pressure", 1.0), "kpa": ("pressure", 1e3),
    "mpa": ("pressure", 1e6), "bar": ("pressure", 1e5),
    "atm": ("pressure", 101325.0),
    "psi": ("pressure", 6894.757293168),
    "mmhg": ("pressure", 133.322387415),
    "torr": ("pressure", 101325.0 / 760.0),
}
_TEMP = {"c": "c", "degc": "c", "celsius": "c",
         "f": "f", "degf": "f", "fahrenheit": "f",
         "k": "k", "kelvin": "k"}
_CATEGORY_FA = {"length": "طول", "mass": "جرم",
                "pressure": "فشار", "temperature": "دما"}


def _to_kelvin(x, unit):
    if unit == "c":
        return x + 273.15
    if unit == "f":
        return (x - 32.0) * 5.0 / 9.0 + 273.15
    return x


def _from_kelvin(x, unit):
    if unit == "c":
        return x - 273.15
    if unit == "f":
        return (x - 273.15) * 9.0 / 5.0 + 32.0
    return x


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def classify(name, v):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"unitconv: واحد {name} باید رشتهٔ متنی باشد")
        key = t.strip().lower().replace("°", "")
        if key in _TEMP:
            return "temperature", _TEMP[key]
        if key in _LINEAR:
            return _LINEAR[key][0], key
        raise EvalError(
            f"unitconv: واحد '{t}' شناخته نیست؛ طول: mm cm m km in ft "
            "yd mi nmi، جرم: mg g kg t oz lb، دما: C F K، فشار: "
            "Pa kPa MPa bar atm psi mmHg torr")

    def unitconv(it, a):
        if len(a) != 3:
            raise EvalError("unitconv سه ورودی می‌خواهد: "
                            "y = unitconv(x, 'km', 'mi')")
        try:
            x = H["as_array"](a[0])
        except EvalError:
            x = None
        if not isinstance(x, np.ndarray) or x.ndim != 2 or x.size == 0:
            raise EvalError("unitconv: مقدار باید ماتریس عددی ناتهی باشد")
        if np.iscomplexobj(x):
            raise EvalError("unitconv: مقدار باید حقیقی باشد")
        x = x.astype(float)
        if not np.all(np.isfinite(x)):
            raise EvalError("unitconv: همهٔ مقدارها باید متناهی باشند")
        cat_from, unit_from = classify("مبدأ", a[1])
        cat_to, unit_to = classify("مقصد", a[2])
        if cat_from != cat_to:
            raise EvalError(
                f"unitconv: تبدیل {_CATEGORY_FA[cat_from]} به "
                f"{_CATEGORY_FA[cat_to]} معنا ندارد؛ هر دو واحد از یک "
                "دسته باشند")
        if cat_from == "temperature":
            kelvin = _to_kelvin(x, unit_from)
            if np.any(kelvin < -1e-9):
                raise EvalError("unitconv: دما زیر صفر مطلق "
                                "(‎-273.15‎ درجهٔ سلسیوس) ناممکن است")
            return _from_kelvin(np.maximum(kelvin, 0.0), unit_to)
        return x * (_LINEAR[unit_from][1] / _LINEAR[unit_to][1])

    return {"unitconv": (
        unitconv,
        "y = unitconv(x, fromUnit, toUnit)\n"
        "تبدیل واحد طول (mm cm m km in ft yd mi nmi)، جرم (mg g kg t oz "
        "lb)، دما (C F K) و فشار (Pa kPa MPa bar atm psi mmHg torr) با "
        "ضرایب تعریفی دقیق؛ روی ماتریس درایه‌به‌درایه اعمال می‌شود و "
        "تبدیل میان دسته‌ها یا دمای زیر صفر مطلق خطاست.\n"
        "مثال: y = unitconv(100, 'C', 'F')",
        (3, 1), "ماتریس و عدد")}
