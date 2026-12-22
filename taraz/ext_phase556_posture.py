"""Phase 556: posture -- REBA grand score and RULA segment scores.

Segment scores follow the published REBA/RULA angle bands; the REBA
grand score (1-15) comes from REBA Tables A, B and C plus load,
coupling and activity scores.  RULA segment scores for the same
posture are reported in info (upper/lower arm, wrist, neck, trunk,
legs) for the RULA worksheet.  Angles are flexion degrees (negative
= extension where meaningful); flags is an optional 0/1 vector
[trunkTwist neckTwist legsUnilateral kneeFlexDeg shoulderRaised
armAbducted armSupported wristDeviation shock couplingScore
activityCount] with couplingScore 0-3 and activityCount 0-3.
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
            raise EvalError(f"posture: {what} باید اسکالر حقیقی باشد")
        x = float(np.asarray(a, dtype=float).ravel()[0])
        if not math.isfinite(x):
            raise EvalError(f"posture: {what} باید متناهی باشد")
        return x

    # REBA Table A: [trunk-1][neck-1][legs-1]
    TABLE_A = [
        [[1, 2, 3, 4], [1, 2, 3, 4], [3, 3, 5, 6]],
        [[2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7]],
        [[2, 4, 5, 6], [4, 5, 6, 7], [5, 6, 7, 8]],
        [[3, 5, 6, 7], [5, 6, 7, 8], [6, 7, 8, 9]],
        [[4, 6, 7, 8], [6, 7, 8, 9], [7, 8, 9, 9]],
    ]
    # REBA Table B: [upperArm-1][lowerArm-1][wrist-1]
    TABLE_B = [
        [[1, 2, 2], [1, 2, 3]],
        [[1, 2, 3], [2, 3, 4]],
        [[3, 4, 5], [4, 5, 5]],
        [[4, 5, 5], [5, 6, 7]],
        [[6, 7, 8], [7, 8, 8]],
        [[7, 8, 8], [8, 9, 9]],
    ]
    # REBA Table C: [scoreA-1][scoreB-1]
    TABLE_C = [
        [1, 1, 1, 2, 3, 3, 4, 5, 6, 7, 7, 7],
        [1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 7, 8],
        [2, 3, 3, 3, 4, 5, 6, 7, 7, 8, 8, 8],
        [3, 4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9],
        [4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9, 9],
        [6, 6, 6, 7, 8, 8, 9, 9, 10, 10, 10, 10],
        [7, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11, 11],
        [8, 8, 8, 9, 10, 10, 10, 10, 10, 11, 11, 11],
        [9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12],
        [10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 12],
        [11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12],
        [12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12],
    ]

    def posture(it, a):
        if len(a) not in (6, 7):
            raise EvalError(
                "posture شش یا هفت ورودی می‌خواهد: "
                "[reba, info] = posture(trunkDeg, neckDeg, "
                "upperArmDeg, lowerArmDeg, wristDeg, loadKg, flags)")
        trunk = scalar(a[0], "زاویهٔ تنه")
        neck = scalar(a[1], "زاویهٔ گردن")
        upper = scalar(a[2], "زاویهٔ بازو")
        lower = scalar(a[3], "زاویهٔ ساعد")
        wrist = scalar(a[4], "زاویهٔ مچ")
        load = scalar(a[5], "جرم بار")
        flags = np.zeros(11)
        if len(a) == 7:
            fa = H["as_array"](a[6]) if not isinstance(a[6], str) \
                else None
            if fa is None or not isinstance(fa, np.ndarray) \
                    or fa.size != 11 or np.iscomplexobj(fa):
                raise EvalError(
                    "posture: flags بردار یازده‌تایی است: [چرخش تنه، "
                    "چرخش گردن، پاهای نامتقارن، خم زانو، شانهٔ بالا، "
                    "بازوی دورشده، بازوی تکیه‌دار، انحراف مچ، ضربه، "
                    "نمرهٔ چنگش 0 تا 3، شمار فعالیت 0 تا 3]")
            flags = np.asarray(fa, dtype=float).ravel()
            if not np.all(np.isfinite(flags)):
                raise EvalError("posture: flags باید متناهی باشد")
        for name, ang in (("تنه", trunk), ("گردن", neck),
                          ("بازو", upper), ("مچ", wrist)):
            if not -90 <= ang <= 180:
                raise EvalError(
                    f"posture: زاویهٔ {name} میان ‎-90‎ و 180 درجه است")
        if not 0 <= lower <= 180:
            raise EvalError(
                "posture: زاویهٔ ساعد میان صفر و 180 درجه است")
        if load < 0:
            raise EvalError("posture: جرم بار نامنفی است")
        binary = [0, 1, 2, 4, 5, 6, 7, 8]
        if np.any((flags[binary] != 0) & (flags[binary] != 1)):
            raise EvalError(
                "posture: پرچم‌های دودویی flags فقط صفر یا یک‌اند")
        if not 0 <= flags[3] <= 180:
            raise EvalError("posture: خم زانو میان صفر و 180 است")
        if flags[9] not in (0, 1, 2, 3) or flags[10] not in (0, 1, 2, 3):
            raise EvalError(
                "posture: نمرهٔ چنگش و شمار فعالیت هر یک 0 تا 3 است")

        # REBA segment scores.
        if trunk == 0:
            s_trunk = 1
        elif -20 <= trunk <= 20:
            s_trunk = 2
        elif trunk > 60:
            s_trunk = 4
        else:
            s_trunk = 3
        s_trunk = min(5, s_trunk + int(flags[0]))
        s_neck = 1 if 0 <= neck <= 20 else 2
        s_neck = min(3, s_neck + int(flags[1]))
        s_legs = 2 if flags[2] else 1
        if flags[3] > 60:
            s_legs += 2
        elif flags[3] >= 30:
            s_legs += 1
        s_legs = min(4, s_legs)
        if -20 <= upper <= 20:
            s_upper = 1
        elif upper < -20 or upper <= 45:
            s_upper = 2
        elif upper <= 90:
            s_upper = 3
        else:
            s_upper = 4
        s_upper += int(flags[4]) + int(flags[5]) - int(flags[6])
        s_upper = max(1, min(6, s_upper))
        s_lower = 1 if 60 <= lower <= 100 else 2
        s_wrist = 1 if abs(wrist) <= 15 else 2
        s_wrist = min(3, s_wrist + int(flags[7]))
        load_score = 0 if load < 5 else 1 if load <= 10 else 2
        load_score += int(flags[8])
        score_a = TABLE_A[s_trunk - 1][s_neck - 1][s_legs - 1] \
            + load_score
        score_b = TABLE_B[s_upper - 1][s_lower - 1][s_wrist - 1] \
            + int(flags[9])
        score_a = min(12, score_a)
        score_b = min(12, score_b)
        reba = TABLE_C[score_a - 1][score_b - 1] + int(flags[10])
        reba = min(15, reba)
        # Action level: 0 negligible(1), 1 low(2-3), 2 medium(4-7),
        # 3 high(8-10), 4 very high(11-15).
        action = 0 if reba == 1 else 1 if reba <= 3 else \
            2 if reba <= 7 else 3 if reba <= 10 else 4

        # RULA segment scores for the same posture.
        r_upper = s_upper
        r_lower = s_lower
        if wrist == 0:
            r_wrist = 1
        elif abs(wrist) <= 15:
            r_wrist = 2
        else:
            r_wrist = 3
        r_wrist = min(4, r_wrist + int(flags[7]))
        if neck < 0:
            r_neck = 4
        elif neck <= 10:
            r_neck = 1
        elif neck <= 20:
            r_neck = 2
        else:
            r_neck = 3
        r_neck = min(6, r_neck + int(flags[1]))
        if trunk == 0:
            r_trunk = 1
        elif 0 < trunk <= 20:
            r_trunk = 2
        elif trunk <= 60:
            r_trunk = 3
        else:
            r_trunk = 4
        r_trunk = min(6, r_trunk + int(flags[0]))
        r_legs = 2 if flags[2] else 1

        fields = ["rebaScore", "actionLevel", "scoreA", "scoreB",
                  "trunkScore", "neckScore", "legsScore",
                  "upperArmScore", "lowerArmScore", "wristScore",
                  "loadScore", "rulaSegments"]
        row = {
            "rebaScore": num(reba),
            "actionLevel": num(action),
            "scoreA": num(score_a),
            "scoreB": num(score_b),
            "trunkScore": num(s_trunk),
            "neckScore": num(s_neck),
            "legsScore": num(s_legs),
            "upperArmScore": num(s_upper),
            "lowerArmScore": num(s_lower),
            "wristScore": num(s_wrist),
            "loadScore": num(load_score),
            # [upperArm lowerArm wrist neck trunk legs]
            "rulaSegments": np.array(
                [[r_upper, r_lower, r_wrist, r_neck, r_trunk,
                  r_legs]], dtype=float),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(reba), info])

    return {"posture": (
        posture,
        "[reba, info] = posture(trunkDeg, neckDeg, upperArmDeg, "
        "lowerArmDeg, wristDeg, loadKg, flags)\n"
        "ارزیابی وضعیت بدن: نمرهٔ کلی REBA از 1 تا 15 با نمره‌های "
        "بخشی از بازه‌های زاویه‌ای منتشرشده و جدول‌های A و B و C "
        "REBA، به‌علاوهٔ نمرهٔ بار، چنگش و فعالیت؛ info سطح اقدام "
        "(0 ناچیز تا 4 بسیار بالا)، نمره‌های A و B و هر بخش و "
        "نمره‌های بخشی RULA همان وضعیت را می‌دهد. زاویه‌ها خم‌شدن به "
        "درجه‌اند (منفی یعنی بازشدن) و flags بردار اختیاری "
        "[چرخش تنه، چرخش گردن، پاهای نامتقارن، خم زانو به درجه، "
        "شانهٔ بالا، بازوی دورشده، بازوی تکیه‌دار، انحراف مچ، ضربه، "
        "نمرهٔ چنگش 0 تا 3، شمار فعالیت 0 تا 3] است.\n"
        "مثال: [reba, info] = posture(0, 0, 0, 80, 0, 0)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
