"""Phase 666: climateidx -- Koppen-Geiger class and climate indices.

From 12 monthly mean temperatures and precipitations: Koppen-Geiger
classification (modern 0 C C/D boundary, hemisphere-aware dry-season
tests), Thornthwaite potential evapotranspiration with day-length
correction at a latitude, a Thornthwaite-Mather soil-moisture
bucket water balance (actual ET, storage, surplus, deficit), UNEP
aridity index, heating/cooling/growing degree-days and Oliver's
precipitation concentration index.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "علوم زمین و محیط زیست"
    OPTS = ["Latitude", "SoilCapacityMm"]
    DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31],
                    dtype=float)
    MID_DOY = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288,
                        319, 349], dtype=float)

    def vec12(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"climateidx: {what} باید عددی باشد")
        a = np.asarray(a, dtype=float).ravel()
        if a.size != 12 or not np.all(np.isfinite(a)):
            raise EvalError(f"climateidx: {what} دقیقاً 12 مقدار ماهانهٔ "
                            "متناهی است (ژانویه تا دسامبر)")
        return a

    def koppen(T, P, lat):
        t_ann = float(T.mean())
        p_ann = float(P.sum())
        t_cold, t_hot = float(T.min()), float(T.max())
        # Summer half-year months (0-based): Apr-Sep north, Oct-Mar south.
        summer = list(range(3, 9)) if lat >= 0 else \
            [9, 10, 11, 0, 1, 2]
        winter = [m for m in range(12) if m not in summer]
        p_summer = float(P[summer].sum())
        p_winter = float(P[winter].sum())
        ps_dry = float(P[summer].min())
        pw_dry = float(P[winter].min())
        ps_wet = float(P[summer].max())
        pw_wet = float(P[winter].max())
        dry_month = int(np.argmin(P))
        if t_hot < 10:
            return "ET" if t_hot > 0 else "EF"
        if p_winter >= 0.7 * p_ann:
            p_th = 20 * t_ann
        elif p_summer >= 0.7 * p_ann:
            p_th = 20 * t_ann + 280
        else:
            p_th = 20 * t_ann + 140
        if p_ann < p_th and p_th > 0:
            kind = "BW" if p_ann < 0.5 * p_th else "BS"
            return kind + ("h" if t_ann >= 18 else "k")
        if t_cold >= 18:
            p_dry = float(P.min())
            if p_dry >= 60:
                return "Af"
            if p_dry >= 100 - p_ann / 25.0:
                return "Am"
            return "Aw" if dry_month in winter else "As"
        main = "C" if t_cold > 0 else "D"
        if ps_dry < 40 and ps_dry < pw_wet / 3.0:
            sub = "s"
        elif pw_dry < ps_wet / 10.0:
            sub = "w"
        else:
            sub = "f"
        months10 = int(np.sum(T >= 10))
        if t_hot >= 22:
            third = "a"
        elif months10 >= 4:
            third = "b"
        elif main == "D" and t_cold <= -38:
            third = "d"
        else:
            third = "c"
        return main + sub + third

    def climateidx(it, a):
        if len(a) < 2:
            raise EvalError("climateidx: [code, info] = climateidx("
                            "monthlyTempC, monthlyPrecipMm, 'Latitude', "
                            "35.7)")
        T = vec12(a[0], "monthlyTempC")
        P = vec12(a[1], "monthlyPrecipMm")
        if np.any((T < -60) | (T > 50)):
            raise EvalError("climateidx: دمای ماهانه میان ‎-60‎ و 50 "
                            "درجه است")
        if np.any(P < 0) or np.any(P > 3000):
            raise EvalError("climateidx: بارش ماهانه میان 0 و 3000 "
                            "میلی‌متر است")
        opts = H["name_value"]("climateidx", list(a[2:]), OPTS)
        lat = float(H["scalar"](opts["Latitude"])) \
            if "Latitude" in opts else 35.0
        if not -90 <= lat <= 90:
            raise EvalError("climateidx: Latitude میان ‎-90‎ و 90 است")
        capacity = float(H["scalar"](opts["SoilCapacityMm"])) \
            if "SoilCapacityMm" in opts else 100.0
        if not 0 < capacity <= 1000:
            raise EvalError("climateidx: SoilCapacityMm میان صفر و "
                            "1000 است")

        # Thornthwaite PET with day-length correction.
        heat = np.sum(np.where(T > 0, (np.maximum(T, 0) / 5.0) ** 1.514, 0.0))
        pet = np.zeros(12)
        if heat > 0:
            coef = (6.75e-7 * heat ** 3 - 7.71e-5 * heat ** 2
                    + 1.792e-2 * heat + 0.49239)
            decl = np.radians(23.45 * np.sin(
                np.radians(360.0 / 365.0 * (284 + MID_DOY))))
            cos_ha = -math.tan(math.radians(lat)) * np.tan(decl)
            day_hours = 24.0 / np.pi * np.arccos(
                np.clip(cos_ha, -1, 1))
            pet = np.where(
                T > 0,
                16.0 * (10.0 * np.maximum(T, 0) / heat) ** coef
                * (day_hours / 12.0) * (DAYS / 30.0), 0.0)

        # Thornthwaite-Mather bucket, spun up over repeated years so
        # storage is in annual equilibrium.
        storage = capacity / 2.0
        aet = surplus = deficit = np.zeros(12)
        for _ in range(50):
            aet = np.zeros(12)
            surplus = np.zeros(12)
            deficit = np.zeros(12)
            for m in range(12):
                if P[m] >= pet[m]:
                    aet[m] = pet[m]
                    excess = P[m] - pet[m]
                    add = min(capacity - storage, excess)
                    storage += add
                    surplus[m] = excess - add
                else:
                    need = pet[m] - P[m]
                    withdraw = min(storage, need)
                    storage -= withdraw
                    aet[m] = P[m] + withdraw
                    deficit[m] = need - withdraw

        code = koppen(T, P, lat)
        p_ann = float(P.sum())
        pet_ann = float(pet.sum())
        aridity = p_ann / pet_ann if pet_ann > 0 else float("inf")
        if aridity < 0.05:
            aridity_class = "hyper-arid"
        elif aridity < 0.20:
            aridity_class = "arid"
        elif aridity < 0.50:
            aridity_class = "semi-arid"
        elif aridity < 0.65:
            aridity_class = "dry sub-humid"
        else:
            aridity_class = "humid"
        hdd = float(np.sum(np.maximum(18 - T, 0) * DAYS))
        cdd = float(np.sum(np.maximum(T - 18, 0) * DAYS))
        gdd = float(np.sum(np.maximum(T - 10, 0) * DAYS))
        pci = float(100 * np.sum(P ** 2) / p_ann ** 2) \
            if p_ann > 0 else float("nan")

        def num(val):
            return np.array([[float(val)]])

        fields = ["koppen", "meanTempC", "annualPrecipMm", "petMm",
                  "aetMm", "surplusMm", "deficitMm", "monthlyPetMm",
                  "monthlyAetMm", "monthlySurplusMm", "monthlyDeficitMm",
                  "aridityIndex", "aridityClass", "heatingDegreeDays",
                  "coolingDegreeDays", "growingDegreeDays10",
                  "precipConcentrationIndex", "hottestMonthC",
                  "coldestMonthC", "monthsAbove10C"]
        row = {
            "koppen": code,
            "meanTempC": num(T.mean()),
            "annualPrecipMm": num(p_ann),
            "petMm": num(pet_ann),
            "aetMm": num(aet.sum()),
            "surplusMm": num(surplus.sum()),
            "deficitMm": num(deficit.sum()),
            "monthlyPetMm": pet.reshape(1, -1),
            "monthlyAetMm": aet.reshape(1, -1),
            "monthlySurplusMm": surplus.reshape(1, -1),
            "monthlyDeficitMm": deficit.reshape(1, -1),
            "aridityIndex": num(aridity),
            "aridityClass": aridity_class,
            "heatingDegreeDays": num(hdd),
            "coolingDegreeDays": num(cdd),
            "growingDegreeDays10": num(gdd),
            "precipConcentrationIndex": num(pci),
            "hottestMonthC": num(T.max()),
            "coldestMonthC": num(T.min()),
            "monthsAbove10C": num(np.sum(T >= 10)),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [code, info])

    return {"climateidx": (
        climateidx,
        "[code, info] = climateidx(monthlyTempC, monthlyPrecipMm, "
        "'Latitude', 35.7)\n"
        "شاخص اقلیمی از ۱۲ دمای میانگین و بارش ماهانه (ژانویه تا "
        "دسامبر): ردهٔ کوپن–گایگر، تبخیر-تعرق پتانسیل تورنت‌ویت با "
        "تصحیح طول روز، بیلان آب خاک با سطل تورنت‌ویت–ماتر (AET و "
        "مازاد و کسری ماهانه و سالانه؛ ظرفیت خاک با SoilCapacityMm)، "
        "شاخص خشکی UNEP، درجه‌روز گرمایش و سرمایش و رشد، و شاخص تمرکز "
        "بارش اولیور.\n"
        "مثال: [code, info] = climateidx([2 4 9 15 21 27 30 29 24 17 "
        "9 4], [50 40 45 35 15 3 1 1 2 15 40 50], 'Latitude', 35.7)",
        (-1, 2), CAT)}
