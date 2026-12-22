"""Phase 667: scsrunoff -- SCS curve-number runoff and hydrograph.

Incremental SCS-CN excess rainfall from a hyetograph (cumulative
form, so initial abstraction is honoured once), convolved with the
SCS triangular unit hydrograph (Tp = dt/2 + 0.6 Tc, Tb = 2.67 Tp,
qp = 0.208 A/Tp per mm), discretely normalised so hydrograph volume
equals runoff volume exactly.  Antecedent-moisture CN adjustment
(AMC I/III) and a rational-method peak-flow comparison are included.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CAT = "علوم زمین و محیط زیست"
    OPTS = ["Lambda", "AMC", "IntensityMmH", "RunoffCoeff"]

    def scsrunoff(it, a):
        if len(a) < 5:
            raise EvalError("scsrunoff: [hydrograph, info] = scsrunoff("
                            "rainMm, CN, areaKm2, TcHours, dtHours)")
        rain_a = H["as_array"](a[0])
        if isinstance(rain_a, str):
            raise EvalError("scsrunoff: rainMm باید عددی باشد")
        rain = np.asarray(rain_a, dtype=float).ravel()
        if rain.size == 0 or rain.size > 100000 \
                or not np.all(np.isfinite(rain)):
            raise EvalError("scsrunoff: rainMm بردار متناهی ناتهی "
                            "بارش هر بازه (میلی‌متر) است")
        if np.any(rain < 0):
            raise EvalError("scsrunoff: بارش نامنفی است")
        try:
            cn = float(H["scalar"](a[1]))
            area = float(H["scalar"](a[2]))
            tc = float(H["scalar"](a[3]))
            dt = float(H["scalar"](a[4]))
        except EvalError:
            raise EvalError("scsrunoff: CN و مساحت و Tc و dt اسکالرند") \
                from None
        if not 0 < cn <= 100:
            raise EvalError("scsrunoff: CN میان صفر و 100 است")
        if area <= 0 or tc <= 0 or dt <= 0:
            raise EvalError("scsrunoff: مساحت و Tc و dt مثبت‌اند")
        if dt > 24 or tc > 240:
            raise EvalError("scsrunoff: dt حداکثر 24 و Tc حداکثر 240 "
                            "ساعت است")
        opts = H["name_value"]("scsrunoff", list(a[5:]), OPTS)
        lam = float(H["scalar"](opts["Lambda"])) \
            if "Lambda" in opts else 0.2
        if not 0 <= lam < 1:
            raise EvalError("scsrunoff: Lambda میان 0 و 1 است")
        amc = float(H["scalar"](opts["AMC"])) if "AMC" in opts else 2.0
        if amc not in (1.0, 2.0, 3.0):
            raise EvalError("scsrunoff: AMC یکی از 1 و 2 و 3 است")
        cn_used = cn
        if amc == 1.0:
            cn_used = cn / (2.281 - 0.01281 * cn)
        elif amc == 3.0:
            cn_used = cn / (0.427 + 0.00573 * cn)
        cn_used = min(cn_used, 100.0)

        S = 25400.0 / cn_used - 254.0
        ia = lam * S
        cum_p = np.cumsum(rain)
        cum_q = np.where(cum_p > ia,
                         (cum_p - ia) ** 2 / (cum_p - ia + S), 0.0)
        excess = np.diff(np.concatenate([[0.0], cum_q]))
        excess = np.maximum(excess, 0.0)
        runoff_depth = float(cum_q[-1])
        total_rain = float(rain.sum())
        volume = runoff_depth * area * 1000.0  # mm x km2 -> m3

        tp = dt / 2.0 + 0.6 * tc
        tb = 2.67 * tp
        qp_per_mm = 0.208 * area / tp
        n_uh = max(1, int(math.ceil(tb / dt)))
        t_mid = (np.arange(n_uh) + 0.5) * dt
        uh = np.where(t_mid <= tp, qp_per_mm * t_mid / tp,
                      qp_per_mm * np.maximum(
                          0.0, (tb - t_mid) / (tb - tp)))
        uh_volume = uh.sum() * dt * 3600.0
        if uh_volume > 0:
            uh = uh * (area * 1000.0 / uh_volume)
        hydro = np.convolve(excess, uh)
        times = (np.arange(hydro.size) + 0.5) * dt
        peak = float(hydro.max()) if hydro.size else 0.0
        t_peak = float(times[int(np.argmax(hydro))]) if hydro.size else 0.0

        rational_peak = float("nan")
        if "IntensityMmH" in opts or "RunoffCoeff" in opts:
            if "IntensityMmH" not in opts or "RunoffCoeff" not in opts:
                raise EvalError("scsrunoff: IntensityMmH و RunoffCoeff "
                                "با هم می‌آیند")
            inten = float(H["scalar"](opts["IntensityMmH"]))
            coeff = float(H["scalar"](opts["RunoffCoeff"]))
            if inten < 0 or not 0 <= coeff <= 1:
                raise EvalError("scsrunoff: شدت نامنفی و ضریب رواناب "
                                "میان 0 و 1 است")
            rational_peak = coeff * inten * area / 3.6

        def num(val):
            return np.array([[float(val)]])

        fields = ["cnUsed", "retentionMm", "initialAbstractionMm",
                  "totalRainMm", "runoffDepthMm", "runoffCoefficient",
                  "runoffVolumeM3", "peakFlowM3s", "timeToPeakH",
                  "tpH", "tbH", "excessMm", "timesH",
                  "unitHydrographM3sPerMm", "rationalPeakM3s"]
        row = {
            "cnUsed": num(cn_used),
            "retentionMm": num(S),
            "initialAbstractionMm": num(ia),
            "totalRainMm": num(total_rain),
            "runoffDepthMm": num(runoff_depth),
            "runoffCoefficient": num(runoff_depth / total_rain)
            if total_rain > 0 else num(0.0),
            "runoffVolumeM3": num(volume),
            "peakFlowM3s": num(peak),
            "timeToPeakH": num(t_peak),
            "tpH": num(tp),
            "tbH": num(tb),
            "excessMm": excess.reshape(1, -1),
            "timesH": times.reshape(1, -1),
            "unitHydrographM3sPerMm": uh.reshape(1, -1),
            "rationalPeakM3s": num(rational_peak),
        }
        info = H["StructArray"](fields, [[row]])
        return H["multi_out"](it, [hydro.reshape(1, -1), info])

    return {"scsrunoff": (
        scsrunoff,
        "[hydrograph, info] = scsrunoff(rainMm, CN, areaKm2, TcHours, "
        "dtHours)\n"
        "هیدرولوژی رواناب SCS: بارش مازاد افزایشی با روش شمارهٔ منحنی "
        "(نگهداشت S و تلفات اولیهٔ Lambda*S، تصحیح رطوبت پیشین با "
        "'AMC' 1 یا 3) پیچیده‌شده با هیدروگراف واحد مثلثی SCS "
        "(Tp = dt/2 + 0.6Tc)؛ هیدروگراف خروجی به مترمکعب بر ثانیه و "
        "حجمش دقیقاً برابر حجم رواناب است. info عمق و حجم رواناب، دبی "
        "اوج و زمان آن و بارش مازاد هر بازه را دارد و با IntensityMmH "
        "و RunoffCoeff دبی اوج روش منطقی نیز مقایسه می‌شود.\n"
        "مثال: [q, info] = scsrunoff([5 15 25 10 2], 80, 12, 2.5, 1)",
        (-1, 2), CAT)}
