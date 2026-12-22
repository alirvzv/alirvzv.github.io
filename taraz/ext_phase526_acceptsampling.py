"""Phase 526: acceptance sampling plan design (acceptsampling).

Design mode: acceptsampling(p1, alpha, p2, beta) finds the single
sampling plan (n, c) of smallest sample size with
Pa(p1) >= 1 - alpha (producer risk at the AQL p1) and
Pa(p2) <= beta (consumer risk at the LTPD p2).  Pa is binomial by
default, Poisson with 'Type','poisson', or hypergeometric with a
finite 'LotSize', N.  For each acceptance number c the smallest n
meeting the consumer point is found by bisection (Pa decreases in
n); c is increased until the producer point holds, which gives the
minimum-n plan.  Eval mode: acceptsampling('eval', n, c, p) returns
Pa(p) for a given plan.
"""
import math

import numpy as np
from scipy import stats as _st


def register(H):
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def scalar(v, what):
        try:
            return float(H["scalar"](v))
        except EvalError:
            raise EvalError(
                f"acceptsampling: {what} اسکالر است") from None

    def make_pa(kind, lot):
        def pa(n, c, p):
            if kind == "binomial":
                return float(_st.binom.cdf(c, n, p))
            if kind == "poisson":
                return float(_st.poisson.cdf(c, n * p))
            d = int(round(p * lot))
            return float(_st.hypergeom.cdf(c, lot, d, n))
        return pa

    def parse_opts(args):
        opts = H["name_value"]("acceptsampling", args,
                               ["Type", "LotSize"])
        kind = H["text_of"](opts.get("Type", "binomial"))
        if kind is None or kind.strip().lower() not in (
                "binomial", "poisson", "hypergeometric"):
            raise EvalError(
                "acceptsampling: Type یکی از 'binomial' و 'poisson' و "
                "'hypergeometric' است")
        kind = kind.strip().lower()
        lot = None
        if "LotSize" in opts:
            lot = scalar(opts["LotSize"], "LotSize")
            if lot != int(lot) or lot < 2:
                raise EvalError(
                    "acceptsampling: LotSize صحیح دست‌کم 2 است")
            lot = int(lot)
            if kind == "binomial":
                kind = "hypergeometric"
        if kind == "hypergeometric" and lot is None:
            raise EvalError(
                "acceptsampling: hypergeometric اندازهٔ بهر LotSize "
                "می‌خواهد")
        return kind, lot

    def acceptsampling(it, a):
        if len(a) == 0:
            raise EvalError(
                "acceptsampling ورودی می‌خواهد: [plan, info] = "
                "acceptsampling(0.01, 0.05, 0.08, 0.10)")
        mode = H["text_of"](a[0])
        if mode is not None:
            if mode.strip().lower() != "eval" or len(a) < 4:
                raise EvalError(
                    "acceptsampling: حالت ارزیابی چنین است: "
                    "acceptsampling('eval', n, c, p)")
            n = scalar(a[1], "n")
            c = scalar(a[2], "c")
            p = scalar(a[3], "p")
            if n != int(n) or n < 1 or c != int(c) or not 0 <= c < n:
                raise EvalError(
                    "acceptsampling: n صحیح مثبت و c صحیح میان 0 و "
                    "n-1 است")
            if not 0 <= p <= 1:
                raise EvalError("acceptsampling: p میان 0 و 1 است")
            kind, lot = parse_opts(a[4:])
            if lot is not None and n > lot:
                raise EvalError(
                    "acceptsampling: n از اندازهٔ بهر بیشتر نمی‌شود")
            pa = make_pa(kind, lot)
            val = pa(int(n), int(c), p)
            fields = ["n", "c", "p", "Pa", "type"]
            row = {"n": num(n), "c": num(c), "p": num(p),
                   "Pa": num(val), "type": kind}
            return multi_out(it, [num(val),
                                  StructArray(fields, [[row]])])
        if len(a) < 4:
            raise EvalError(
                "acceptsampling چهار ورودی می‌خواهد: p1 و alpha و p2 "
                "و beta")
        p1 = scalar(a[0], "p1")
        alpha = scalar(a[1], "alpha")
        p2 = scalar(a[2], "p2")
        beta = scalar(a[3], "beta")
        if not 0 < p1 < p2 < 1:
            raise EvalError("acceptsampling: 0 < p1 < p2 < 1 لازم است")
        if not (0 < alpha < 0.5 and 0 < beta < 0.5):
            raise EvalError(
                "acceptsampling: alpha و beta میان 0 و 0.5‌اند")
        kind, lot = parse_opts(a[4:])
        pa = make_pa(kind, lot)
        n_max = lot if lot is not None else 10_000_000
        best = None
        c = 0
        while c <= 10000:
            # Smallest n > c with Pa(p2) <= beta (Pa decreasing in n).
            lo, hi = c + 1, None
            if pa(lo, c, p2) <= beta:
                n_c = lo
            else:
                hi = lo * 2
                while hi <= n_max and pa(hi, c, p2) > beta:
                    hi *= 2
                if hi > n_max:
                    hi = n_max
                    if pa(hi, c, p2) > beta:
                        break
                lo_b, hi_b = lo, hi
                while lo_b < hi_b:
                    mid = (lo_b + hi_b) // 2
                    if pa(mid, c, p2) <= beta:
                        hi_b = mid
                    else:
                        lo_b = mid + 1
                n_c = lo_b
            if best is not None and n_c >= best[0]:
                # Larger c cannot beat the incumbent sample size once
                # the required n starts growing past it.
                if c > best[1] + 2:
                    break
            if pa(n_c, c, p1) >= 1 - alpha:
                if best is None or n_c < best[0]:
                    best = (n_c, c)
            c += 1
            if best is not None and c > best[1] + 5:
                break
        if best is None:
            raise EvalError(
                "acceptsampling: با این خطرها و بهر طرحی یافت نشد؛ "
                "نقاط را از هم دورتر کن")
        n, c = best
        fields = ["n", "c", "p1", "alpha", "PaAtP1", "p2", "beta",
                  "PaAtP2", "type", "lotSize"]
        row = {"n": num(n), "c": num(c), "p1": num(p1),
               "alpha": num(alpha), "PaAtP1": num(pa(n, c, p1)),
               "p2": num(p2), "beta": num(beta),
               "PaAtP2": num(pa(n, c, p2)), "type": kind,
               "lotSize": num(lot if lot is not None else float("nan"))}
        return multi_out(it, [np.array([[n, c]], dtype=float),
                              StructArray(fields, [[row]])])

    return {"acceptsampling": (
        acceptsampling,
        "[plan, info] = acceptsampling(p1, alpha, p2, beta, 'Type', "
        "'binomial'|'poisson'|'hypergeometric', 'LotSize', N)\n"
        "طراحی طرح نمونه‌برداری تکی با کمینهٔ اندازهٔ نمونه: plan برابر "
        "[n c] چنان‌که Pa(p1) >= 1-alpha (خطر تولیدکننده در AQL) و "
        "Pa(p2) <= beta (خطر مصرف‌کننده در LTPD) باشد؛ جست‌وجو روی c و "
        "دونیم‌سازی روی n انجام می‌شود. با LotSize توزیع فوق‌هندسی بهر "
        "متناهی به کار می‌رود. حالت ارزیابی: Pa = "
        "acceptsampling('eval', n, c, p) احتمال پذیرش طرح داده‌شده است. "
        "info هر دو Pa تحقق‌یافته را گزارش می‌کند.\n"
        "مثال: [plan, info] = acceptsampling(0.01, 0.05, 0.08, 0.10)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
