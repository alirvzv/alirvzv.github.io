"""Phase 555: ergonomics -- NIOSH lifting equation (metric).

RWL = LC * HM * VM * DM * AM * FM * CM with load constant 23 kg,
H/V/D in cm, asymmetry A in degrees, frequency in lifts/min and
duration in hours; coupling is 'good', 'fair' or 'poor'.  FM comes
from the NIOSH frequency table (duration bands <=1h, 1-2h, 2-8h;
V below or at/above 75 cm), linearly interpolated between tabulated
frequencies.  Lifting index LI = load / RWL.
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
            raise EvalError(
                f"ergonomics: {what} باید اسکالر حقیقی باشد")
        x = float(np.asarray(a, dtype=float).ravel()[0])
        if not math.isfinite(x):
            raise EvalError(f"ergonomics: {what} باید متناهی باشد")
        return x

    # NIOSH FM table rows: duration band, then V<75 / V>=75.
    FREQ = [0.2, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
            14, 15]
    FM = [
        ([1.00, 0.97, 0.94, 0.91, 0.88, 0.84, 0.80, 0.75, 0.70,
          0.60, 0.52, 0.45, 0.41, 0.37, 0.34, 0.31, 0.28],
         [1.00, 0.97, 0.94, 0.91, 0.88, 0.84, 0.80, 0.75, 0.70,
          0.60, 0.52, 0.45, 0.41, 0.37, 0.34, 0.31, 0.28]),
        ([0.95, 0.92, 0.88, 0.84, 0.79, 0.72, 0.60, 0.50, 0.42,
          0.35, 0.30, 0.26, 0.23, 0.21, 0.19, 0.17, 0.13],
         [0.95, 0.92, 0.88, 0.84, 0.79, 0.72, 0.60, 0.50, 0.42,
          0.35, 0.30, 0.26, 0.23, 0.21, 0.19, 0.17, 0.13]),
        ([0.85, 0.81, 0.75, 0.65, 0.55, 0.45, 0.35, 0.27, 0.22,
          0.18, 0.15, 0.13, 0.12, 0.10, 0.09, 0.08, 0.07],
         [0.85, 0.81, 0.75, 0.65, 0.55, 0.45, 0.35, 0.27, 0.22,
          0.18, 0.15, 0.13, 0.12, 0.10, 0.09, 0.08, 0.07]),
    ]

    def ergonomics(it, a):
        if len(a) != 8:
            raise EvalError(
                "ergonomics هشت ورودی می‌خواهد: [LI, info] = "
                "ergonomics(loadKg, H, V, D, A, freq, durationH, "
                "coupling)")
        load = scalar(a[0], "جرم بار")
        horiz = scalar(a[1], "فاصلهٔ افقی H")
        vert = scalar(a[2], "ارتفاع دست V")
        travel = scalar(a[3], "مسافت عمودی D")
        asym = scalar(a[4], "زاویهٔ نامتقارنی A")
        freq = scalar(a[5], "بسامد بلندکردن")
        duration = scalar(a[6], "مدت کار")
        coupling = H["text_of"](a[7])
        if load <= 0:
            raise EvalError("ergonomics: جرم بار مثبت است")
        if not 0 < horiz <= 63:
            raise EvalError(
                "ergonomics: H میان صفر و 63 سانتی‌متر است؛ بیرون "
                "از آن معادلهٔ NIOSH کاربرد ندارد")
        if not 0 <= vert <= 175:
            raise EvalError(
                "ergonomics: V میان صفر و 175 سانتی‌متر است")
        if not 0 < travel <= 175:
            raise EvalError(
                "ergonomics: D میان صفر و 175 سانتی‌متر است")
        if not 0 <= asym <= 135:
            raise EvalError(
                "ergonomics: A میان صفر و 135 درجه است")
        if not 0 < freq <= 15:
            raise EvalError(
                "ergonomics: بسامد میان صفر و 15 بلندکردن در دقیقه است")
        if not 0 < duration <= 8:
            raise EvalError(
                "ergonomics: مدت کار میان صفر و 8 ساعت است")
        if coupling is None or coupling.strip().lower() not in \
                ("good", "fair", "poor"):
            raise EvalError(
                "ergonomics: coupling یکی از 'good' یا 'fair' یا "
                "'poor' است")
        coupling = coupling.strip().lower()

        hm = 1.0 if horiz < 25 else 25.0 / horiz
        vm = 1.0 - 0.003 * abs(vert - 75.0)
        dm = 1.0 if travel < 25 else 0.82 + 4.5 / travel
        am = 1.0 - 0.0032 * asym
        band = 0 if duration <= 1 else 1 if duration <= 2 else 2
        table = FM[band][1 if vert >= 75 else 0]
        fm = float(np.interp(freq, FREQ, table))
        if coupling == "good":
            cm = 1.0
        elif coupling == "fair":
            cm = 0.95 if vert < 75 else 1.0
        else:
            cm = 0.90
        rwl = 23.0 * hm * vm * dm * am * fm * cm
        li = load / rwl
        fields = ["rwlKg", "liftingIndex", "HM", "VM", "DM", "AM",
                  "FM", "CM", "riskLevel"]
        risk = 1 if li <= 1 else 2 if li <= 3 else 3
        row = {
            "rwlKg": num(rwl),
            "liftingIndex": num(li),
            "HM": num(hm), "VM": num(vm), "DM": num(dm),
            "AM": num(am), "FM": num(fm), "CM": num(cm),
            # 1: LI<=1 acceptable, 2: 1<LI<=3 increased risk,
            # 3: LI>3 high risk (NIOSH guidance bands).
            "riskLevel": num(risk),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(li), info])

    return {"ergonomics": (
        ergonomics,
        "[LI, info] = ergonomics(loadKg, H, V, D, A, freq, "
        "durationH, coupling)\n"
        "معادلهٔ بلندکردن NIOSH (متریک): حد وزن توصیه‌شده "
        "RWL = 23*HM*VM*DM*AM*FM*CM کیلوگرم و شاخص بلندکردن "
        "LI = load/RWL. H فاصلهٔ افقی دست تا بدن، V ارتفاع دست و D "
        "مسافت عمودی جابه‌جایی به سانتی‌متر، A زاویهٔ نامتقارنی به "
        "درجه، freq بلندکردن در دقیقه، durationH مدت کار به ساعت و "
        "coupling یکی از 'good' و 'fair' و 'poor' است؛ FM از جدول "
        "بسامد NIOSH می‌آید. info همهٔ ضریب‌ها، RWL و سطح ریسک "
        "(1 تا LI یک، 2 تا سه، 3 بالای سه) را می‌دهد.\n"
        "مثال: [LI, info] = ergonomics(10, 50, 75, 25, 0, 1, 1, "
        "'good')",
        (8, 2), "جعبه‌ابزار مهندسی صنایع")}
