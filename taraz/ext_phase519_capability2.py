"""Phase 519: process capability, extended (capability2).

Stronger sibling of the core capability: Cp/Cpl/Cpu/Cpk/Cpm with the
within-subgroup sigma (Rbar/d2 for subgroup rows, MRbar/1.128 for
individuals), Pp/Ppk with the overall s, expected and observed ppm,
yield, Bissell confidence interval for Cpk, chi-square interval for
Cp, and the percentile (non-normal) indices from the 0.135 / 50 /
99.865 percentiles.  NaN or [] leaves a spec side open.
"""
import math

import numpy as np
from scipy import stats as _st

_D2 = {2: 1.128, 3: 1.693, 4: 2.059, 5: 2.326, 6: 2.534, 7: 2.704,
       8: 2.847, 9: 2.970, 10: 3.078, 11: 3.173, 12: 3.258, 13: 3.336,
       14: 3.407, 15: 3.472, 16: 3.532, 17: 3.588, 18: 3.640,
       19: 3.689, 20: 3.735, 21: 3.778, 22: 3.819, 23: 3.858,
       24: 3.895, 25: 3.931}


def _c4(n):
    return math.sqrt(2.0 / (n - 1)) * math.exp(
        math.lgamma(n / 2.0) - math.lgamma((n - 1) / 2.0))


def register(H):
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def spec(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"capability2: {what} عدد یا [] یا NaN است")
        a = np.asarray(a, dtype=float)
        if a.size == 0:
            return float("nan")
        if a.size != 1:
            raise EvalError(f"capability2: {what} اسکالر است")
        return float(a.ravel()[0])

    def capability2(it, a):
        if len(a) < 3:
            raise EvalError(
                "capability2 سه ورودی می‌خواهد: [idx, info] = "
                "capability2(data, LSL, USL, 'Target', T)")
        data = H["as_array"](a[0])
        if isinstance(data, str):
            raise EvalError("capability2: data عددی است")
        data = np.asarray(data, dtype=float)
        if data.size < 2 or not np.all(np.isfinite(data)):
            raise EvalError(
                "capability2: data دست‌کم دو اندازه‌گیری متناهی دارد")
        lsl = spec(a[1], "LSL")
        usl = spec(a[2], "USL")
        if math.isnan(lsl) and math.isnan(usl):
            raise EvalError(
                "capability2: دست‌کم یک حد مشخصه لازم است")
        if not math.isnan(lsl) and not math.isnan(usl) and usl <= lsl:
            raise EvalError("capability2: USL از LSL بزرگ‌تر است")
        opts = H["name_value"]("capability2", a[3:],
                               ["Target", "Alpha"])
        target = None
        if "Target" in opts:
            target = spec(opts["Target"], "Target")
            if math.isnan(target):
                raise EvalError("capability2: Target متناهی است")
        alpha = 0.05
        if "Alpha" in opts:
            try:
                alpha = float(H["scalar"](opts["Alpha"]))
            except EvalError:
                raise EvalError(
                    "capability2: Alpha اسکالر است") from None
            if not 0 < alpha < 1:
                raise EvalError("capability2: Alpha میان 0 و 1 است")
        if target is None:
            if not (math.isnan(lsl) or math.isnan(usl)):
                target = 0.5 * (lsl + usl)
            else:
                target = usl if math.isnan(lsl) else lsl

        if data.ndim == 2 and min(data.shape) > 1:
            m, nsub = data.shape
            if nsub > 25:
                raise EvalError(
                    "capability2: اندازهٔ زیرگروه تا 25 است")
            rbar = float((data.max(axis=1) - data.min(axis=1)).mean())
            sbar = float(data.std(axis=1, ddof=1).mean())
            sigma_w = rbar / _D2[nsub]
            sigma_w_s = sbar / _c4(nsub)
            df_within = m * (nsub - 1)
            x = data.ravel()
        else:
            if min(data.shape) != 1:
                raise EvalError(
                    "capability2: data بردار یا ماتریس زیرگروه‌هاست")
            x = data.ravel()
            mr = np.abs(np.diff(x))
            sigma_w = float(mr.mean()) / _D2[2]
            sigma_w_s = float("nan")
            nsub = 1
            df_within = x.size - 1
        n = x.size
        mu = float(x.mean())
        s = float(x.std(ddof=1))
        if sigma_w <= 0 or s <= 0:
            raise EvalError(
                "capability2: پراکندگی صفر است و شاخص تعریف نمی‌شود")

        def indices(sigma):
            cp = ((usl - lsl) / (6 * sigma)
                  if not (math.isnan(lsl) or math.isnan(usl))
                  else float("nan"))
            cpl = ((mu - lsl) / (3 * sigma)
                   if not math.isnan(lsl) else float("nan"))
            cpu = ((usl - mu) / (3 * sigma)
                   if not math.isnan(usl) else float("nan"))
            sides = [v for v in (cpl, cpu) if not math.isnan(v)]
            return cp, cpl, cpu, min(sides)

        cp, cpl, cpu, cpk = indices(sigma_w)
        pp, ppl, ppu, ppk = indices(s)
        tau = math.sqrt(sigma_w ** 2 + (mu - target) ** 2)
        cpm = ((usl - lsl) / (6 * tau)
               if not (math.isnan(lsl) or math.isnan(usl))
               else float("nan"))

        def ppm(sigma):
            p = 0.0
            if not math.isnan(lsl):
                p += _st.norm.cdf((lsl - mu) / sigma)
            if not math.isnan(usl):
                p += 1 - _st.norm.cdf((usl - mu) / sigma)
            return 1e6 * p

        ppm_w, ppm_o = ppm(sigma_w), ppm(s)
        obs = float(np.mean(
            ((x < lsl) if not math.isnan(lsl) else False)
            | ((x > usl) if not math.isnan(usl) else False))) * 1e6
        # Bissell CI for Cpk; chi-square CI for Cp (within df).
        z = _st.norm.ppf(1 - alpha / 2)
        se = math.sqrt(1.0 / (9 * n) + cpk ** 2 / (2 * (n - 1)))
        cpk_ci = [cpk - z * se, cpk + z * se]
        if math.isnan(cp):
            cp_ci = [float("nan"), float("nan")]
        else:
            cp_ci = [cp * math.sqrt(
                        _st.chi2.ppf(alpha / 2, df_within) / df_within),
                     cp * math.sqrt(
                        _st.chi2.ppf(1 - alpha / 2, df_within)
                        / df_within)]
        # Percentile (non-normal) indices.
        qlo, qmed, qhi = np.percentile(x, [0.135, 50, 99.865])
        cp_pct = ((usl - lsl) / (qhi - qlo)
                  if not (math.isnan(lsl) or math.isnan(usl))
                  and qhi > qlo else float("nan"))
        pct_sides = []
        if not math.isnan(lsl) and qmed > qlo:
            pct_sides.append((qmed - lsl) / (qmed - qlo))
        if not math.isnan(usl) and qhi > qmed:
            pct_sides.append((usl - qmed) / (qhi - qmed))
        cpk_pct = min(pct_sides) if pct_sides else float("nan")

        idx = np.array([[cp, cpk, cpm, pp, ppk, ppm_w, ppm_o,
                         1 - ppm_o / 1e6]])
        fields = ["mean", "sigmaWithin", "sigmaWithinS", "sigmaOverall",
                  "n", "subgroupSize", "Cp", "Cpl", "Cpu", "Cpk", "Cpm",
                  "Pp", "Ppl", "Ppu", "Ppk", "ppmWithin", "ppmOverall",
                  "ppmObserved", "yieldOverall", "CpkCI", "CpCI",
                  "CpPercentile", "CpkPercentile", "target"]
        row = {"mean": num(mu), "sigmaWithin": num(sigma_w),
               "sigmaWithinS": num(sigma_w_s), "sigmaOverall": num(s),
               "n": num(n), "subgroupSize": num(nsub),
               "Cp": num(cp), "Cpl": num(cpl), "Cpu": num(cpu),
               "Cpk": num(cpk), "Cpm": num(cpm), "Pp": num(pp),
               "Ppl": num(ppl), "Ppu": num(ppu), "Ppk": num(ppk),
               "ppmWithin": num(ppm_w), "ppmOverall": num(ppm_o),
               "ppmObserved": num(obs),
               "yieldOverall": num(1 - ppm_o / 1e6),
               "CpkCI": np.array([cpk_ci]),
               "CpCI": np.array([cp_ci]),
               "CpPercentile": num(cp_pct),
               "CpkPercentile": num(cpk_pct), "target": num(target)}
        return multi_out(it, [idx, StructArray(fields, [[row]])])

    return {"capability2": (
        capability2,
        "[idx, info] = capability2(data, LSL, USL, 'Target', T, "
        "'Alpha', 0.05)\n"
        "قابلیت فرایند گسترده (گونهٔ قوی‌تر capability): idx برابر "
        "[Cp Cpk Cpm Pp Ppk ppmWithin ppmOverall yield] است. data "
        "ماتریس زیرگروه‌ها (sigmaWithin = Rbar/d2 و در info نیز "
        "Sbar/c4) یا بردار افراد (MRbar/1.128) است؛ Pp و Ppk با s کلی "
        "ساخته می‌شوند. [] یا NaN یک سمت را باز می‌گذارد. info افزون بر "
        "Cpl و Cpu و Ppl و Ppu، ppm موردانتظار و مشاهده‌شده، فاصلهٔ "
        "اطمینان Cpk (Bissell) و Cp (خی‌دو) و شاخص‌های صدکی غیرنرمال "
        "از صدک‌های 0.135 و 50 و 99.865 را دارد؛ Cpm فاصلهٔ میانگین تا "
        "Target (پیش‌فرض وسط مشخصه) را جریمه می‌کند.\n"
        "مثال: [idx, info] = capability2([8 9 10 11 12 9 10 11], 4, 16)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
