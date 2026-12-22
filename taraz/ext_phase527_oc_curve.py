"""Phase 527: operating-characteristic curve, AOQ and ATI (oc_curve).

Single plan oc_curve(n, c, p) and double plan
oc_curve([n1 c1 r1 n2 c2], p): Pa(p) over a grid of fraction
defective, with rectifying inspection quantities when a lot size
is given: AOQ = Pa * p * (N - n)/N (single; ASN-based for double)
and ATI = n + (1 - Pa)(N - n).  info carries AOQL and its p
(maximized on a fine grid then refined), the p values where
Pa = 0.95 / 0.50 / 0.10 (AQL-like, indifference, LTPD-like points,
by bisection) and the average sample number for double plans.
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

    def oc_curve(it, a):
        if len(a) < 2:
            raise EvalError(
                "oc_curve ورودی می‌خواهد: [tbl, info] = "
                "oc_curve(80, 2, 0:0.01:0.1, 'LotSize', 1000) یا "
                "oc_curve([50 1 4 50 4], p)")
        first = H["as_array"](a[0])
        if isinstance(first, str):
            raise EvalError("oc_curve: طرح عددی است")
        first = np.asarray(first, dtype=float)
        if first.size == 1:
            if len(a) < 3:
                raise EvalError(
                    "oc_curve: طرح تکی n و c و p می‌خواهد")
            try:
                n = float(H["scalar"](a[0]))
                c = float(H["scalar"](a[1]))
            except EvalError:
                raise EvalError("oc_curve: n و c اسکالرند") from None
            if n != int(n) or n < 1 or c != int(c) or not 0 <= c < n:
                raise EvalError(
                    "oc_curve: n صحیح مثبت و c صحیح میان 0 و n-1 است")
            plan = ("single", int(n), int(c))
            p_arg, rest = a[2], a[3:]
        elif first.size == 5 and min(first.shape) == 1:
            vals = first.ravel()
            if np.any(vals != np.round(vals)):
                raise EvalError("oc_curve: پارامترهای طرح صحیح‌اند")
            n1, c1, r1, n2, c2 = (int(v) for v in vals)
            if not (n1 >= 1 and n2 >= 1 and 0 <= c1 < r1 <= n1 + 1
                    and c1 < c2 < n1 + n2):
                raise EvalError(
                    "oc_curve: طرح دوتایی [n1 c1 r1 n2 c2] با "
                    "0 <= c1 < r1 و c1 < c2 می‌خواهد")
            plan = ("double", n1, c1, r1, n2, c2)
            p_arg, rest = a[1], a[2:]
        else:
            raise EvalError(
                "oc_curve: یا (n, c, p) طرح تکی یا ([n1 c1 r1 n2 c2], "
                "p) طرح دوتایی")
        pmat = H["as_array"](p_arg)
        if isinstance(pmat, str):
            raise EvalError("oc_curve: p بردار عددی است")
        pmat = np.asarray(pmat, dtype=float)
        if pmat.size == 0 or min(pmat.shape) != 1 or np.any(
                (pmat < 0) | (pmat > 1)):
            raise EvalError("oc_curve: p میان 0 و 1 است")
        p = pmat.ravel()
        opts = H["name_value"]("oc_curve", rest, ["LotSize"])
        lot = None
        if "LotSize" in opts:
            try:
                lot = float(H["scalar"](opts["LotSize"]))
            except EvalError:
                raise EvalError("oc_curve: LotSize اسکالر است") from None
            if lot != int(lot) or lot < 2:
                raise EvalError("oc_curve: LotSize صحیح دست‌کم 2 است")
            lot = int(lot)

        def pa_asn(pv):
            pv = np.asarray(pv, dtype=float)
            if plan[0] == "single":
                _, n, c = plan
                if lot is not None:
                    if n > lot:
                        raise EvalError(
                            "oc_curve: n از اندازهٔ بهر بیشتر نمی‌شود")
                    d = np.round(pv * lot).astype(int)
                    pa = _st.hypergeom.cdf(c, lot, d, n)
                else:
                    pa = _st.binom.cdf(c, n, pv)
                return pa, np.full(pv.shape, float(n))
            _, n1, c1, r1, n2, c2 = plan
            if lot is not None and n1 + n2 > lot:
                raise EvalError(
                    "oc_curve: n1+n2 از اندازهٔ بهر بیشتر نمی‌شود")
            # Binomial double sampling (lot correction negligible
            # unless the lot is small; documented in help).
            pa1 = _st.binom.cdf(c1, n1, pv)
            pa = pa1.copy()
            asn = np.full(pv.shape, float(n1))
            for d1 in range(c1 + 1, r1):
                pd1 = _st.binom.pmf(d1, n1, pv)
                pa = pa + pd1 * _st.binom.cdf(c2 - d1, n2, pv)
                asn = asn + n2 * pd1
            return pa, asn

        pa, asn = pa_asn(p)
        if lot is not None:
            aoq = pa * p * np.maximum(lot - asn, 0) / lot
            ati = asn + (1 - pa) * np.maximum(lot - asn, 0)
        else:
            aoq = pa * p
            ati = asn.copy()
        tbl = np.column_stack([p, pa, aoq, ati, asn])

        # AOQL on a fine grid + golden-section refinement (binomial
        # form, smooth in p).
        def aoq_at(pv):
            pa_v, asn_v = pa_asn(np.array([pv]))
            if lot is not None:
                return float(pa_v[0] * pv
                             * max(lot - asn_v[0], 0) / lot)
            return float(pa_v[0] * pv)
        grid = np.linspace(0.0001, 0.9999, 400)
        pa_g, asn_g = pa_asn(grid)
        aoq_g = pa_g * grid * (
            np.maximum(lot - asn_g, 0) / lot if lot is not None else 1)
        i_best = int(np.argmax(aoq_g))
        lo = grid[max(i_best - 1, 0)]
        hi = grid[min(i_best + 1, grid.size - 1)]
        gr = (math.sqrt(5) - 1) / 2
        x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
        for _ in range(60):
            if aoq_at(x1) < aoq_at(x2):
                lo = x1
            else:
                hi = x2
            x1, x2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
        p_aoql = 0.5 * (lo + hi)
        aoql = aoq_at(p_aoql)

        def p_at_pa(target):
            lo_p, hi_p = 0.0, 1.0
            for _ in range(80):
                mid = 0.5 * (lo_p + hi_p)
                pa_m, _ = pa_asn(np.array([mid]))
                if pa_m[0] > target:
                    lo_p = mid
                else:
                    hi_p = mid
            return 0.5 * (lo_p + hi_p)

        fields = ["planType", "AOQL", "pAtAOQL", "pPa95", "pPa50",
                  "pPa10", "lotSize"]
        row = {"planType": plan[0], "AOQL": num(aoql),
               "pAtAOQL": num(p_aoql), "pPa95": num(p_at_pa(0.95)),
               "pPa50": num(p_at_pa(0.50)), "pPa10": num(p_at_pa(0.10)),
               "lotSize": num(lot if lot is not None else float("nan"))}
        return multi_out(it, [tbl, StructArray(fields, [[row]])])

    return {"oc_curve": (
        oc_curve,
        "[tbl, info] = oc_curve(n, c, p, 'LotSize', N)  یا  "
        "oc_curve([n1 c1 r1 n2 c2], p, 'LotSize', N)\n"
        "منحنی مشخصهٔ عملکرد طرح نمونه‌برداری تکی یا دوتایی: ستون‌های "
        "tbl برابر [p Pa AOQ ATI ASN] است. با LotSize احتمال پذیرش "
        "طرح تکی فوق‌هندسی و AOQ = Pa*p*(N-n)/N و "
        "ATI = n + (1-Pa)*(N-n) بازرسی اصلاحی است؛ بی آن AOQ = Pa*p. "
        "طرح دوتایی با c1 پذیرش و r1 رد در نمونهٔ نخست و c2 در مجموع "
        "دو نمونه حساب می‌شود (دوجمله‌ای). info حد کیفیت خروجی AOQL و "
        "p آن و pهای متناظر Pa برابر 0.95 و 0.50 و 0.10 را دارد.\n"
        "مثال: [tbl, info] = oc_curve(80, 2, 0:0.01:0.1, 'LotSize', "
        "1000)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
