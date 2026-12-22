"""Phase 557: noiseexposure -- noise dose, TWA and Leq.

For level L (dBA) held t hours, allowed time T = 8 / 2^((L -
criterion)/exchange); dose percent = 100 * sum(t_i / T_i) and
TWA = criterion + exchange * log2(dose/100).  Defaults are the
NIOSH criterion 85 dBA with a 3 dB exchange rate; OSHA is
noiseexposure(levels, hours, 90, 5).  Leq is the energy-average
level over the measured period.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, what):
        a = H["as_array"](v) if not isinstance(v, str) else None
        if a is None or not isinstance(a, np.ndarray) \
                or np.iscomplexobj(a) or a.size == 0 \
                or min(a.shape) != 1:
            raise EvalError(
                f"noiseexposure: {what} باید بردار حقیقی باشد")
        x = np.asarray(a, dtype=float).ravel()
        if not np.all(np.isfinite(x)):
            raise EvalError(f"noiseexposure: {what} باید متناهی باشد")
        return x

    def scalar(v, what):
        x = vec(v, what)
        if x.size != 1:
            raise EvalError(f"noiseexposure: {what} اسکالر است")
        return float(x[0])

    def noiseexposure(it, a):
        if len(a) not in (2, 3, 4):
            raise EvalError(
                "noiseexposure دو تا چهار ورودی می‌خواهد: "
                "[twa, info] = noiseexposure(levelsDbA, hours, "
                "criterion, exchange)")
        levels = vec(a[0], "ترازهای صدا")
        hours = vec(a[1], "مدت هر تراز")
        criterion = scalar(a[2], "تراز معیار") if len(a) >= 3 else 85.0
        exchange = scalar(a[3], "نرخ مبادله") if len(a) == 4 else 3.0
        if len(levels) != len(hours):
            raise EvalError(
                "noiseexposure: levels و hours هم‌طول باشند")
        if np.any(levels < 0) or np.any(levels > 200):
            raise EvalError(
                "noiseexposure: تراز صدا میان صفر و 200 دسی‌بل است")
        if np.any(hours <= 0):
            raise EvalError("noiseexposure: مدت هر تراز مثبت است")
        if criterion <= 0 or exchange <= 0:
            raise EvalError(
                "noiseexposure: تراز معیار و نرخ مبادله مثبت‌اند")

        allowed = 8.0 / 2.0 ** ((levels - criterion) / exchange)
        dose = 100.0 * float(np.sum(hours / allowed))
        twa = criterion + exchange * math.log2(dose / 100.0)
        leq = 10.0 * math.log10(
            float(np.sum(hours * 10.0 ** (levels / 10.0)))
            / float(np.sum(hours)))
        fields = ["dosePct", "twaDbA", "leqDbA", "allowedHours",
                  "doseContributions", "totalHours", "maxLevelDbA",
                  "overLimit"]
        row = {
            "dosePct": num(dose),
            "twaDbA": num(twa),
            "leqDbA": num(leq),
            "allowedHours": allowed.reshape(1, -1),
            "doseContributions": (100.0 * hours
                                  / allowed).reshape(1, -1),
            "totalHours": num(np.sum(hours)),
            "maxLevelDbA": num(np.max(levels)),
            "overLimit": H["logical_scalar"](dose > 100.0),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(twa), info])

    return {"noiseexposure": (
        noiseexposure,
        "[twa, info] = noiseexposure(levelsDbA, hours, criterion, "
        "exchange)\n"
        "مواجههٔ صدا: برای هر تراز L دسی‌بل به مدت t ساعت، زمان مجاز "
        "T = 8/2^((L-criterion)/exchange) ساعت، دوز درصد "
        "100*sum(t/T) و میانگین وزنی زمانی "
        "TWA = criterion + exchange*log2(dose/100) است. پیش‌فرض "
        "معیار NIOSH یعنی 85 دسی‌بل و نرخ مبادلهٔ 3 است؛ برای OSHA "
        "criterion=90 و exchange=5 بده. info دوز، Leq انرژی‌میانگین، "
        "زمان مجاز و سهم دوز هر تراز و پرچم گذشتن از حد را می‌دهد.\n"
        "مثال: [twa, info] = noiseexposure([90 80], [4 4], 90, 5)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
