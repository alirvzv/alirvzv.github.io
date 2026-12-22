"""Phase 838: metaanalysis -- fixed + DerSimonian-Laird pooling.

Inverse-variance fixed effect; Cochran Q, I^2, and the DL
between-study variance tau^2 = max(0, (Q-df)/(sum w - sum w^2/sum w))
give the random-effects pooled estimate and its interval.
"""
import math

from scipy.stats import chi2, norm


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vec(v, name):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"metaanalysis: {name} بردار عددی "
                            "است") from None
        if arr.size == 0 or min(arr.shape) != 1 \
                or not np.all(np.isfinite(arr)):
            raise EvalError(f"metaanalysis: {name} بردار ناتهی "
                            "متناهی است")
        return arr.ravel()

    def metaanalysis(it, a):
        if len(a) != 2:
            raise EvalError("metaanalysis دو ورودی می‌خواهد: "
                            "[pooled, info] = metaanalysis(effect, "
                            "se)")
        effect = vec(a[0], "effect")
        se = vec(a[1], "se")
        if len(effect) != len(se):
            raise EvalError("metaanalysis: effect و se هم‌طول‌اند "
                            "(یک عضو برای هر مطالعه)")
        if len(effect) < 2:
            raise EvalError("metaanalysis: دست‌کم 2 مطالعه لازم "
                            "است")
        if np.any(se <= 0):
            raise EvalError("metaanalysis: se خطای معیار هر "
                            "مطالعه و مثبت است")
        w = 1 / se ** 2
        fe = float(np.sum(w * effect) / np.sum(w))
        fe_se = math.sqrt(1 / np.sum(w))
        q = float(np.sum(w * (effect - fe) ** 2))
        df = len(effect) - 1
        denom = np.sum(w) - np.sum(w ** 2) / np.sum(w)
        tau2 = max(0.0, (q - df) / denom) if denom > 0 else 0.0
        w_re = 1 / (se ** 2 + tau2)
        re = float(np.sum(w_re * effect) / np.sum(w_re))
        re_se = math.sqrt(1 / np.sum(w_re))
        i2 = max(0.0, (q - df) / q) * 100 if q > 0 else 0.0
        z = norm.ppf(0.975)
        z_re = re / re_se
        fields = ["feSE", "reSE", "feCI", "reCI", "Q", "df",
                  "qPvalue", "iSquared", "tau2", "weightsFE",
                  "weightsRE", "zRE", "pRE"]
        row = {
            "feSE": num(fe_se),
            "reSE": num(re_se),
            "feCI": np.array([[fe - z * fe_se, fe + z * fe_se]]),
            "reCI": np.array([[re - z * re_se, re + z * re_se]]),
            "Q": num(q),
            "df": num(df),
            "qPvalue": num(float(chi2.sf(q, df))),
            "iSquared": num(i2),
            "tau2": num(tau2),
            "weightsFE": np.array([100 * w / np.sum(w)]),
            "weightsRE": np.array([100 * w_re / np.sum(w_re)]),
            "zRE": num(z_re),
            "pRE": num(float(2 * norm.sf(abs(z_re)))),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [np.array([[fe, re]]), info])

    return {
        "metaanalysis": (
            metaanalysis,
            "[pooled, info] = metaanalysis(effect, se)\n"
            "فراتحلیل اندازه‌های اثر مطالعات با خطای معیار هر یک: "
            "pooled بردار [اثر ثابت، اثر تصادفی] است؛ اثر ثابت "
            "وزن‌دهی وارون واریانس و اثر تصادفی روش "
            "درسیمونیان–لرد با واریانس بین‌مطالعه‌ای tau2. info "
            "خطاها و بازه‌های اطمینان ۹۵ درصد، آمارهٔ ناهمگنی "
            "Q با درجهٔ آزادی و p آن، I2 درصدی، tau2 و وزن "
            "درصدی هر مطالعه در هر دو مدل را می‌دهد.\n"
            "مثال: [pooled, info] = metaanalysis([0.2 0.5 0.1 "
            "0.8], [0.15 0.2 0.1 0.3])",
            (-1, 2), "سلامت و اپیدمیولوژی"),
    }
