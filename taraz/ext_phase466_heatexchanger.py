"""Phase 466: heatexchanger -- LMTD and effectiveness-NTU sizing.

Two modes, chosen by the first argument:

  'lmtd'  [lmtd, info] = heatexchanger('lmtd', Thi, Tho, Tci, Tco,
          arrangement) -- log mean temperature difference for
          'counter' or 'parallel' flow; with 'Q' (and optionally
          'U') it also returns the required UA (and area A = UA/U).
  'ntu'   [Q, info] = heatexchanger('ntu', Thi, Tci, Ch, Cc, UA,
          arrangement) -- effectiveness-NTU rating: Q, outlet
          temperatures, effectiveness, NTU, Cr and the LMTD implied
          by the outlets (so Q = UA * LMTD can be checked).
          Arrangements: 'counter', 'parallel', 'crossflow' (both
          fluids unmixed).  A capacity rate may be inf (phase
          change, Cr = 0).

Temperatures in any consistent unit (differences matter), Ch/Cc in
W/K, UA in W/K, Q in W.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def scalar(v, what, allow_inf=False):
        a = H["as_array"](v) if not isinstance(v, str) else None
        if a is None or not isinstance(a, np.ndarray) or a.size != 1 \
                or np.iscomplexobj(a):
            raise EvalError(
                f"heatexchanger: {what} باید اسکالر حقیقی باشد")
        x = float(np.asarray(a, dtype=float).ravel()[0])
        if math.isnan(x) or (math.isinf(x) and not allow_inf):
            raise EvalError(f"heatexchanger: {what} باید متناهی باشد")
        return x

    def lmtd_value(dt1, dt2):
        if dt1 <= 0 or dt2 <= 0:
            raise EvalError(
                "heatexchanger: اختلاف دمای دو سر باید مثبت باشد؛ "
                "دماها با آرایش جریان نمی‌خوانند (تقاطع دما)")
        if abs(dt1 - dt2) < 1e-12 * max(dt1, dt2):
            return 0.5 * (dt1 + dt2)
        return (dt1 - dt2) / math.log(dt1 / dt2)

    def effectiveness(ntu, cr, arrangement):
        if cr == 0.0:
            return 1.0 - math.exp(-ntu)
        if arrangement == "counter":
            if abs(cr - 1.0) < 1e-12:
                return ntu / (1.0 + ntu)
            e = math.exp(-ntu * (1.0 - cr))
            return (1.0 - e) / (1.0 - cr * e)
        if arrangement == "parallel":
            return (1.0 - math.exp(-ntu * (1.0 + cr))) / (1.0 + cr)
        # Crossflow, both fluids unmixed (Incropera correlation).
        return 1.0 - math.exp(
            (math.exp(-cr * ntu ** 0.78) - 1.0)
            / (cr * ntu ** 0.22))

    def arrangement_of(v, allowed):
        if not isinstance(v, str) \
                or v.strip().lower() not in allowed:
            raise EvalError(
                "heatexchanger: آرایش جریان یکی از "
                + "، ".join(f"'{s}'" for s in allowed) + " است")
        return v.strip().lower()

    def heatexchanger(it, a):
        if len(a) < 1 or not isinstance(a[0], str):
            raise EvalError(
                "heatexchanger با حالت آغاز می‌شود: "
                "heatexchanger('lmtd', Thi, Tho, Tci, Tco, 'counter') "
                "یا heatexchanger('ntu', Thi, Tci, Ch, Cc, UA, "
                "'counter')")
        mode = a[0].strip().lower()
        if mode == "lmtd":
            if len(a) < 6 or len(a) % 2 == 1:
                raise EvalError(
                    "heatexchanger('lmtd', Thi, Tho, Tci, Tco, "
                    "arrangement) پنج ورودی و گزینه‌های 'Q' و 'U' "
                    "می‌خواهد")
            thi, tho = scalar(a[1], "Thi"), scalar(a[2], "Tho")
            tci, tco = scalar(a[3], "Tci"), scalar(a[4], "Tco")
            arr = arrangement_of(a[5], ("counter", "parallel"))
            opts = H["name_value"]("heatexchanger", a[6:], ["Q", "U"])
            if not thi > tho:
                raise EvalError("heatexchanger: سیال گرم باید سرد "
                                "شود: Thi > Tho")
            if not tco > tci:
                raise EvalError("heatexchanger: سیال سرد باید گرم "
                                "شود: Tco > Tci")
            if arr == "counter":
                dt1, dt2 = thi - tco, tho - tci
            else:
                dt1, dt2 = thi - tci, tho - tco
            lm = lmtd_value(dt1, dt2)
            q = scalar(opts["Q"], "Q") if "Q" in opts else float("nan")
            if "Q" in opts and q <= 0:
                raise EvalError("heatexchanger: Q باید مثبت باشد")
            ua = q / lm if "Q" in opts else float("nan")
            area = float("nan")
            if "U" in opts:
                ucoef = scalar(opts["U"], "U")
                if ucoef <= 0:
                    raise EvalError("heatexchanger: U باید مثبت باشد")
                if "Q" in opts:
                    area = ua / ucoef
            fields = ["lmtd", "dt1", "dt2", "arrangement", "Q",
                      "UA", "area"]
            row = {"lmtd": num(lm), "dt1": num(dt1), "dt2": num(dt2),
                   "arrangement": arr, "Q": num(q), "UA": num(ua),
                   "area": num(area)}
            info = StructArray(fields, [[row]])
            return multi_out(it, [num(lm), info])

        if mode == "ntu":
            if len(a) != 7:
                raise EvalError(
                    "heatexchanger('ntu', Thi, Tci, Ch, Cc, UA, "
                    "arrangement) شش ورودی پس از حالت می‌خواهد")
            thi, tci = scalar(a[1], "Thi"), scalar(a[2], "Tci")
            ch = scalar(a[3], "Ch", allow_inf=True)
            cc = scalar(a[4], "Cc", allow_inf=True)
            ua = scalar(a[5], "UA")
            arr = arrangement_of(
                a[6], ("counter", "parallel", "crossflow"))
            if not thi > tci:
                raise EvalError("heatexchanger: باید Thi > Tci باشد")
            if ch <= 0 or cc <= 0:
                raise EvalError("heatexchanger: نرخ ظرفیت گرمایی "
                                "Ch و Cc مثبت‌اند (inf برای تغییر "
                                "فاز)")
            if ua < 0:
                raise EvalError("heatexchanger: UA نامنفی است")
            cmin, cmax = min(ch, cc), max(ch, cc)
            cr = 0.0 if math.isinf(cmax) else cmin / cmax
            ntu = ua / cmin
            eps = effectiveness(ntu, cr, arr) if ntu > 0 else 0.0
            q = eps * cmin * (thi - tci)
            tho = thi - q / ch if math.isfinite(ch) else thi
            tco = tci + q / cc if math.isfinite(cc) else tci
            if arr == "parallel":
                dt1, dt2 = thi - tci, tho - tco
            else:
                dt1, dt2 = thi - tco, tho - tci
            lm = lmtd_value(dt1, dt2) if q > 0 else float("nan")
            fields = ["Q", "Tho", "Tco", "effectiveness", "NTU",
                      "Cr", "Cmin", "lmtd", "arrangement"]
            row = {"Q": num(q), "Tho": num(tho), "Tco": num(tco),
                   "effectiveness": num(eps), "NTU": num(ntu),
                   "Cr": num(cr), "Cmin": num(cmin), "lmtd": num(lm),
                   "arrangement": arr}
            info = StructArray(fields, [[row]])
            return multi_out(it, [num(q), info])

        raise EvalError("heatexchanger: حالت یکی از 'lmtd' و 'ntu' "
                        "است")

    return {"heatexchanger": (
        heatexchanger,
        "[out, info] = heatexchanger(mode, ...)\n"
        "مبدل حرارتی با دو روش: 'lmtd' اختلاف دمای میانگین "
        "لگاریتمی را از چهار دمای سرها و آرایش 'counter' یا "
        "'parallel' می‌دهد و با گزینهٔ 'Q' (و 'U') مقدار UA و سطح "
        "لازم را نیز حساب می‌کند؛ 'ntu' با دمای ورودی‌ها، نرخ‌های "
        "ظرفیت Ch و Cc و UA، بار حرارتی Q و دمای خروجی‌ها و "
        "اثربخشی را با روش ε-NTU می‌دهد (آرایش‌ها: counter، "
        "parallel، crossflow؛ Cc یا Ch برابر inf یعنی تغییر فاز).\n"
        "مثال: [Q, info] = heatexchanger('ntu', 100, 20, 2000, "
        "3000, 4000, 'counter')",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
