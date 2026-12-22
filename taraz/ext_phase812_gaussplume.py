"""Phase 812: gaussplume -- Gaussian plume air dispersion.

gaussplume(Q, u, H, stability, receptors, stack, urban): emission
rate Q g/s, wind speed u m/s at stack height, physical stack
height H m, Pasquill stability class 1..6 or 'A'..'F', receptors
rows [x y z] in metres (x downwind > 0).  Dispersion coefficients
are the Briggs formulas, rural by default or urban with urban=1.
Ground reflection is included.  Optional stack =
[diameter exitVelocity stackTempK ambientTempK] adds Briggs
buoyant plume rise to the effective height.  Concentrations are
returned in ug/m3.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def sigmas(cls, x, urban):
        if urban:
            table = {
                1: (0.32, 0.0004, 0.24, None),
                2: (0.32, 0.0004, 0.24, None),
                3: (0.22, 0.0004, 0.20, 0.0),
                4: (0.16, 0.0004, 0.14, 0.0003),
                5: (0.11, 0.0004, 0.08, 0.0015),
                6: (0.11, 0.0004, 0.08, 0.0015),
            }
            ay, by, az, bz = table[cls]
            sy = ay * x / np.sqrt(1 + by * x)
            if bz is None:
                sz = az * x * np.sqrt(1 + 0.001 * x)
            elif bz == 0.0:
                sz = az * x
            else:
                sz = az * x / np.sqrt(1 + bz * x)
            return sy, sz
        sy_coef = {1: 0.22, 2: 0.16, 3: 0.11, 4: 0.08, 5: 0.06,
                   6: 0.04}[cls]
        sy = sy_coef * x / np.sqrt(1 + 0.0001 * x)
        if cls == 1:
            sz = 0.20 * x
        elif cls == 2:
            sz = 0.12 * x
        elif cls == 3:
            sz = 0.08 * x / np.sqrt(1 + 0.0002 * x)
        elif cls == 4:
            sz = 0.06 * x / np.sqrt(1 + 0.0015 * x)
        elif cls == 5:
            sz = 0.03 * x / (1 + 0.0003 * x)
        else:
            sz = 0.016 * x / (1 + 0.0003 * x)
        return sy, sz

    def gaussplume(it, a):
        if not 5 <= len(a) <= 7:
            raise EvalError(
                "gaussplume پنج تا هفت ورودی می‌خواهد: "
                "[C, info] = gaussplume(Q, u, H, stability, "
                "receptors, stack, urban)")
        try:
            q_rate = float(H["scalar"](a[0]))
            wind = float(H["scalar"](a[1]))
            height = float(H["scalar"](a[2]))
        except (EvalError, TypeError, ValueError):
            raise EvalError("gaussplume: Q و u و H اسکالرند") \
                from None
        if not math.isfinite(q_rate) or q_rate < 0:
            raise EvalError("gaussplume: نرخ نشر Q نامنفی g/s "
                            "است")
        if not math.isfinite(wind) or wind <= 0:
            raise EvalError("gaussplume: سرعت باد u مثبت m/s "
                            "است")
        if not math.isfinite(height) or height < 0:
            raise EvalError("gaussplume: ارتفاع دودکش H نامنفی "
                            "m است")
        text = H["text_of"](a[3])
        if text is not None:
            letter = text.strip().upper()
            if letter not in "ABCDEF" or len(letter) != 1:
                raise EvalError("gaussplume: کلاس پایداری حرف "
                                "A تا F یا عدد ۱ تا ۶ است")
            cls = "ABCDEF".index(letter) + 1
        else:
            try:
                cls = float(H["scalar"](a[3]))
            except (EvalError, TypeError, ValueError):
                raise EvalError("gaussplume: کلاس پایداری حرف "
                                "A تا F یا عدد ۱ تا ۶ است") \
                    from None
            if cls != int(cls) or not 1 <= cls <= 6:
                raise EvalError("gaussplume: کلاس پایداری عدد "
                                "صحیح ۱ تا ۶ است")
            cls = int(cls)
        try:
            receptors = np.asarray(H["as_array"](a[4]),
                                   dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError("gaussplume: receptors ماتریس عددی "
                            "است") from None
        if receptors.ndim != 2 or receptors.shape[1] != 3 \
                or receptors.shape[0] == 0 \
                or not np.all(np.isfinite(receptors)):
            raise EvalError(
                "gaussplume: receptors سطرهای [x y z] متر است")
        if receptors.shape[0] > 100000:
            raise EvalError("gaussplume: بیش از ۱۰۰۰۰۰ گیرنده "
                            "پذیرفته نیست")
        if np.any(receptors[:, 0] <= 0) \
                or np.any(receptors[:, 2] < 0):
            raise EvalError("gaussplume: x گیرنده مثبت (پایین‌دست) "
                            "و z نامنفی است")
        rise = 0.0
        if len(a) >= 6:
            try:
                stack = np.asarray(H["as_array"](a[5]),
                                   dtype=float)
            except (EvalError, TypeError, ValueError):
                raise EvalError("gaussplume: stack بردار عددی "
                                "است") from None
            if stack.size != 4 or min(stack.shape) != 1 \
                    or not np.all(np.isfinite(stack)):
                raise EvalError(
                    "gaussplume: stack یعنی [قطر m، سرعت خروج "
                    "m/s، دمای دود K، دمای محیط K]")
            diam, v_exit, t_stack, t_amb = stack.ravel()
            if diam <= 0 or v_exit < 0 or t_stack <= 0 \
                    or t_amb <= 0:
                raise EvalError("gaussplume: قطر و دماها مثبت و "
                                "سرعت خروج نامنفی است")
            # Briggs buoyant rise; cold plumes get no rise here.
            flux = 9.81 * v_exit * diam ** 2 \
                * (t_stack - t_amb) / (4.0 * t_stack)
            if flux > 0:
                if flux < 55:
                    rise = 21.425 * flux ** 0.75 / wind
                else:
                    rise = 38.71 * flux ** 0.6 / wind
        urban = 0
        if len(a) == 7:
            try:
                urban = float(H["scalar"](a[6]))
            except (EvalError, TypeError, ValueError):
                raise EvalError("gaussplume: urban اسکالر است") \
                    from None
            if urban not in (0, 1):
                raise EvalError("gaussplume: urban صفر (روستایی) "
                                "یا یک (شهری) است")
        x, y, z = receptors[:, 0], receptors[:, 1], receptors[:, 2]
        sy, sz = sigmas(cls, x, bool(urban))
        h_eff = height + rise
        conc = (q_rate / (2 * math.pi * wind * sy * sz)
                * np.exp(-y ** 2 / (2 * sy ** 2))
                * (np.exp(-(z - h_eff) ** 2 / (2 * sz ** 2))
                   + np.exp(-(z + h_eff) ** 2 / (2 * sz ** 2))))
        conc_ug = conc * 1e6
        row = {
            "sigmaY": sy.reshape(1, -1),
            "sigmaZ": sz.reshape(1, -1),
            "effectiveHeight": num(h_eff),
            "plumeRise": num(rise),
            "maxConcentration": num(conc_ug.max()),
            "stabilityClass": "ABCDEF"[cls - 1],
        }
        info = StructArray(list(row.keys()), [[row]])
        return multi_out(it, [conc_ug.reshape(-1, 1), info])

    return {
        "gaussplume": (
            gaussplume,
            "[C, info] = gaussplume(Q, u, H, stability, "
            "receptors, stack, urban)\n"
            "پراکنش هوای گاوسی (مدل پلوم): Q نرخ نشر g/s، u سرعت "
            "باد m/s، H ارتفاع دودکش m، stability کلاس پاسکیل "
            "۱ تا ۶ یا 'A' تا 'F' و receptors سطرهای [x y z] متر "
            "با x پایین‌دست مثبت است. ضرایب پراکنش فرمول‌های "
            "بریگز است (روستایی پیش‌فرض، urban=1 شهری) و بازتاب "
            "زمین در مدل هست. stack اختیاری یعنی [قطر، سرعت خروج، "
            "دمای دود K، دمای محیط K] و خیز شناوری بریگز را به "
            "ارتفاع مؤثر می‌افزاید. C غلظت ug/m3 هر گیرنده "
            "(ستونی) و info سیگماها، ارتفاع مؤثر، خیز پلوم و "
            "غلظت بیشینه را می‌دهد.\n"
            "مثال: [C, info] = gaussplume(10, 5, 50, 'D', "
            "[1000 0 0; 500 100 0])",
            (-1, 2), "انرژی و محیط‌زیست"),
    }
