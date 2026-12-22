"""Phase 269: approximate solar position (sunpos).

NOAA solar-calculator approximation: fractional-year series for the
equation of time and declination, true solar time, hour angle, then
zenith/azimuth.  Accuracy is roughly a tenth of a degree for
2000-2050, ample for planning but not for surveying.  Sunrise/sunset
use the conventional 90.833-degree zenith (refraction + solar disc)
and are empty strings during polar day/night.
"""
import math
from datetime import datetime


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def sunpos(it, a):
        if len(a) not in (3, 4):
            raise EvalError("sunpos سه یا چهار ورودی می‌خواهد: "
                            "[az, el, info] = sunpos('2026-06-21 12:00', "
                            "35.69, 51.39, 3.5)")
        t = H["text_of"](a[0])
        if t is None:
            raise EvalError("sunpos: زمان باید رشتهٔ "
                            "'YYYY-MM-DD HH:MM' به وقت محلی باشد")
        when = None
        for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
            try:
                when = datetime.strptime(t.strip(), fmt)
                break
            except ValueError:
                continue
        if when is None:
            raise EvalError("sunpos: زمان باید مانند "
                            "'2026-06-21 12:00' باشد")
        try:
            lat = float(H["scalar"](a[1]))
            lon = float(H["scalar"](a[2]))
            tz = float(H["scalar"](a[3])) if len(a) == 4 else 0.0
        except EvalError:
            raise EvalError("sunpos: عرض و طول جغرافیایی و اختلاف ساعت "
                            "با UTC باید عدد اسکالر باشند") from None
        if not -90 <= lat <= 90:
            raise EvalError("sunpos: عرض جغرافیایی میان ‎-90‎ و 90 است")
        if not -180 <= lon <= 180:
            raise EvalError("sunpos: طول جغرافیایی میان ‎-180‎ و 180 است")
        if not -12 <= tz <= 14:
            raise EvalError("sunpos: اختلاف ساعت با UTC میان ‎-12‎ و "
                            "14 است")

        doy = when.timetuple().tm_yday
        hour = when.hour + when.minute / 60.0 + when.second / 3600.0
        gamma = 2 * math.pi / 365.0 * (doy - 1 + (hour - 12) / 24.0)
        eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(gamma)
                           - 0.032077 * math.sin(gamma)
                           - 0.014615 * math.cos(2 * gamma)
                           - 0.040849 * math.sin(2 * gamma))
        decl = (0.006918 - 0.399912 * math.cos(gamma)
                + 0.070257 * math.sin(gamma)
                - 0.006758 * math.cos(2 * gamma)
                + 0.000907 * math.sin(2 * gamma)
                - 0.002697 * math.cos(3 * gamma)
                + 0.00148 * math.sin(3 * gamma))
        time_offset = eqtime + 4 * lon - 60 * tz
        tst = (hour * 60 + time_offset) % 1440.0
        ha_deg = tst / 4.0 - 180.0
        if ha_deg < -180:
            ha_deg += 360.0
        lat_r = math.radians(lat)
        ha_r = math.radians(ha_deg)
        cos_zen = (math.sin(lat_r) * math.sin(decl)
                   + math.cos(lat_r) * math.cos(decl) * math.cos(ha_r))
        zenith = math.degrees(math.acos(max(-1.0, min(1.0, cos_zen))))
        elevation = 90.0 - zenith
        # NOAA refraction correction (degrees), by elevation band.
        if elevation > 85:
            refr = 0.0
        elif elevation > 5:
            te = math.tan(math.radians(elevation))
            refr = (58.1 / te - 0.07 / te ** 3
                    + 0.000086 / te ** 5) / 3600.0
        elif elevation > -0.575:
            refr = (1735 + elevation * (-518.2 + elevation
                    * (103.4 + elevation * (-12.79
                                            + 0.711 * elevation)))) / 3600.0
        else:
            refr = (-20.772 / math.tan(math.radians(elevation))) / 3600.0
        elevation_corr = elevation + refr
        azimuth = (math.degrees(math.atan2(
            math.sin(ha_r),
            math.cos(ha_r) * math.sin(lat_r)
            - math.tan(decl) * math.cos(lat_r))) + 180.0) % 360.0

        cos_ha0 = (math.cos(math.radians(90.833))
                   / (math.cos(lat_r) * math.cos(decl))
                   - math.tan(lat_r) * math.tan(decl))
        if -1.0 <= cos_ha0 <= 1.0:
            ha0 = math.degrees(math.acos(cos_ha0))
            sunrise_min = 720 - 4 * (lon + ha0) - eqtime + 60 * tz
            sunset_min = 720 - 4 * (lon - ha0) - eqtime + 60 * tz
            fmt = lambda m: "%02d:%02d" % (int(m % 1440) // 60,
                                           int(round(m % 1440)) % 60)
            sunrise, sunset = fmt(sunrise_min), fmt(sunset_min)
            day_length = 2 * ha0 * 4 / 60.0
        else:
            sunrise = sunset = ""
            day_length = 24.0 if cos_ha0 < -1 else 0.0

        fields = ["azimuthDeg", "elevationDeg", "declinationDeg",
                  "hourAngleDeg", "equationOfTimeMin", "sunrise",
                  "sunset", "dayLengthHours", "isDay"]
        row = {
            "azimuthDeg": num(azimuth),
            "elevationDeg": num(elevation_corr),
            "declinationDeg": num(math.degrees(decl)),
            "hourAngleDeg": num(ha_deg),
            "equationOfTimeMin": num(eqtime),
            "sunrise": sunrise,
            "sunset": sunset,
            "dayLengthHours": num(day_length),
            "isDay": H["logical_scalar"](elevation_corr > -0.833),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(azimuth), num(elevation_corr), info])

    return {"sunpos": (
        sunpos,
        "[az, el, info] = sunpos(datetime, lat, lon, utcOffset)\n"
        "موقعیت تقریبی خورشید (روش NOAA، دقت حدود یک‌دهم درجه): سمت از "
        "شمال و ارتفاع از افق به درجه، و ساختار info با میل خورشید، "
        "زاویهٔ ساعتی، معادلهٔ زمان، طلوع و غروب و طول روز. زمان ورودی "
        "محلی است و utcOffset اختلاف ساعت با UTC (پیش‌فرض صفر).\n"
        "مثال: [az, el] = sunpos('2026-06-21 12:00', 35.6892, 51.3890, 3.5)",
        (-1, 3), "زمان و مکان")}
