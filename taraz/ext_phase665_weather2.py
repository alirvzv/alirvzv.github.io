"""Phase 665: wxindices -- meteorological indices from observations.

From air temperature, relative humidity, wind and pressure:
saturation/actual vapour pressure (Bolton-Magnus), dew point and
frost point, wet-bulb temperature (Stull 2011), heat index
(Rothfusz/NWS), wind chill (NWS), Australian apparent temperature,
absolute humidity, mixing ratio, virtual temperature, air density,
density altitude and lifting-condensation-level cloud base.
All inputs broadcast elementwise.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "علوم زمین و محیط زیست"

    def arr(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"wxindices: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"wxindices: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.size == 0 or a.size > 1000000 \
                or not np.all(np.isfinite(a)):
            raise EvalError(f"wxindices: {what} آرایهٔ متناهی ناتهی است")
        return a

    def wxindices(it, a):
        if len(a) not in (2, 3, 4):
            raise EvalError("wxindices: [dewpoint, info] = wxindices("
                            "tempC, relHumidity, windKmh, pressureHpa)")
        T = arr(a[0], "tempC")
        RH = arr(a[1], "relHumidity")
        wind = arr(a[2], "windKmh") if len(a) >= 3 else np.zeros(1)
        pres = arr(a[3], "pressureHpa") if len(a) == 4 \
            else np.full(1, 1013.25)
        try:
            T, RH, wind, pres = np.broadcast_arrays(T, RH, wind, pres)
        except ValueError:
            raise EvalError("wxindices: ورودی‌ها هم‌اندازه یا اسکالرند") \
                from None
        T, RH, wind, pres = (x.astype(float)
                             for x in (T, RH, wind, pres))
        if np.any((T < -90) | (T > 60)):
            raise EvalError("wxindices: دما میان ‎-90‎ و 60 درجهٔ "
                            "سانتی‌گراد است")
        if np.any((RH <= 0) | (RH > 100)):
            raise EvalError("wxindices: رطوبت نسبی میان صفر (ناشامل) "
                            "و 100 درصد است")
        if np.any(wind < 0) or np.any(wind > 500):
            raise EvalError("wxindices: سرعت باد میان 0 و 500 کیلومتر "
                            "بر ساعت است")
        if np.any((pres < 300) | (pres > 1100)):
            raise EvalError("wxindices: فشار میان 300 و 1100 هکتوپاسکال "
                            "است")

        es = 6.112 * np.exp(17.67 * T / (T + 243.5))
        e = RH / 100.0 * es
        ln_e = np.log(e / 6.112)
        dew = 243.5 * ln_e / (17.67 - ln_e)
        # Frost point: Magnus over ice inverted.
        frost = 272.62 * ln_e / (22.46 - ln_e)
        # Stull (2011) wet-bulb approximation, valid roughly
        # -20..50 C and RH 5..99 %.
        wet = (T * np.arctan(0.151977 * np.sqrt(RH + 8.313659))
               + np.arctan(T + RH) - np.arctan(RH - 1.676331)
               + 0.00391838 * RH ** 1.5 * np.arctan(0.023101 * RH)
               - 4.686035)
        wet = np.minimum(wet, T)
        # Heat index (NWS): simple Steadman first, Rothfusz if hot.
        TF = T * 9 / 5 + 32
        hi_simple = 0.5 * (TF + 61.0 + (TF - 68.0) * 1.2 + RH * 0.094)
        hi = (hi_simple + TF) / 2
        hot = hi >= 80
        if np.any(hot):
            t, r = TF, RH
            roth = (-42.379 + 2.04901523 * t + 10.14333127 * r
                    - 0.22475541 * t * r - 0.00683783 * t ** 2
                    - 0.05481717 * r ** 2 + 0.00122874 * t ** 2 * r
                    + 0.00085282 * t * r ** 2
                    - 0.00000199 * t ** 2 * r ** 2)
            low_rh = (r < 13) & (t >= 80) & (t <= 112)
            roth = np.where(low_rh, roth - ((13 - r) / 4)
                            * np.sqrt(np.maximum(
                                0.0, (17 - np.abs(t - 95)) / 17)), roth)
            high_rh = (r > 85) & (t >= 80) & (t <= 87)
            roth = np.where(high_rh,
                            roth + ((r - 85) / 10) * ((87 - t) / 5),
                            roth)
            hi = np.where(hot, roth, hi)
        heat_index = (hi - 32) * 5 / 9
        # Wind chill (NWS metric), defined T <= 10 C, wind >= 4.8.
        v16 = np.maximum(wind, 0.0) ** 0.16
        chill = 13.12 + 0.6215 * T - 11.37 * v16 + 0.3965 * T * v16
        wind_chill = np.where((T <= 10) & (wind >= 4.8), chill, T)
        apparent = T + 0.33 * e - 0.70 * (wind / 3.6) - 4.0
        abs_hum = 216.7 * e / (T + 273.15)
        mixing = 622.0 * e / np.maximum(pres - e, 1e-9)
        spec_hum = mixing / (1000.0 + mixing)
        t_virt = (T + 273.15) * (1 + 0.61 * spec_hum) - 273.15
        density = ((pres - e) * 100.0 / (287.05 * (T + 273.15))
                   + e * 100.0 / (461.5 * (T + 273.15)))
        dens_alt_m = 145366.45 * (1 - (density / 1.225) ** 0.234969) \
            * 0.3048
        lcl_m = 125.0 * np.maximum(T - dew, 0.0)
        vpd = es - e

        fields = ["tempC", "relHumidity", "dewpointC", "frostpointC",
                  "wetBulbC", "heatIndexC", "windChillC", "apparentC",
                  "satVapourHpa", "vapourHpa", "vapourDeficitHpa",
                  "absoluteHumidityGm3", "mixingRatioGkg",
                  "virtualTempC", "airDensityKgm3", "densityAltitudeM",
                  "cloudBaseM"]
        vals = [T, RH, dew, frost, wet, heat_index, wind_chill,
                apparent, es, e, vpd, abs_hum, mixing, t_virt, density,
                dens_alt_m, lcl_m]
        row = {f: np.asarray(v, dtype=float)
               for f, v in zip(fields, vals)}
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [dew, info])

    return {"wxindices": (
        wxindices,
        "[dewpoint, info] = wxindices(tempC, relHumidity, windKmh, "
        "pressureHpa)\n"
        "شاخص‌های هواشناسی از مشاهده: نقطهٔ شبنم و یخ‌زدگی و دمای تر "
        "(Stull)، شاخص گرما (Rothfusz)، سوز باد (NWS)، دمای ظاهری، "
        "فشار بخار اشباع و کسری آن، رطوبت مطلق و نسبت آمیختگی، دمای "
        "مجازی، چگالی هوا و ارتفاع چگالی، و پایهٔ ابر از سطح میعان "
        "بالارونده. باد و فشار اختیاری‌اند (پیش‌فرض صفر و 1013.25) و "
        "ورودی‌ها عنصر‌به‌عنصر پخش می‌شوند.\n"
        "مثال: [td, info] = wxindices(35, 40, 15, 1010)",
        (-1, 2), CAT)}
