#!/usr/bin/env python3
"""Phase 668 tests: seisstats. Hand-computed Gutenberg-Richter values."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Mags [4 4 4 5 6], Mc=4, bin 0.1: mean 4.6,
# b = log10(e)/(4.6-(4-0.05)) = 0.434294/0.65 = 0.668145.
src = "[b, info] = seisstats([4 4 4 5 6], 10, 'Mc', 4.0, 'TargetMag', 6); "
assert abs(num(src + "x = b;") - 0.6681453567742341) < 1e-9
assert num(src + "x = info.nAboveMc;") == 5
assert abs(num(src + "x = info.meanMagAboveMc;") - 4.6) < 1e-12
# Annual a = log10(5/10) + b*4 = 2.371551; rate>=6 = 10^(a-6b).
assert abs(num(src + "x = info.aValueAnnual;") - 2.3715514314329553) < 1e-9
assert abs(num(src + "x = info.ratePerYearTarget;")
           - 0.02305044376417295) < 1e-9
assert abs(num(src + "x = info.returnPeriodYears;")
           - 1 / 0.02305044376417295) < 1e-6
# Poisson probability in 1 year = 1-exp(-rate).
assert abs(num(src + "x = info.probAtLeastOne;")
           - (1 - math.exp(-0.02305044376417295))) < 1e-9
src = ("[b, info] = seisstats([4 4 4 5 6], 10, 'Mc', 4.0, "
       "'TargetMag', 6, 'ForecastYears', 50); ")
assert abs(num(src + "x = info.probAtLeastOne;")
           - (1 - math.exp(-50 * 0.02305044376417295))) < 1e-9
# Moment/energy: dominated by the M6: Mo = 10^(1.5*6+9.1).
src = "[b, info] = seisstats([4 4 4 5 6], 10, 'Mc', 4.0); "
mo6 = 10 ** 18.1
assert mo6 < num(src + "x = info.totalMomentNm;") < 1.1 * mo6
assert 6.0 < num(src + "x = info.equivalentMw;") < 6.05
assert num(src + "x = info.maxMag;") == 6
# b uncertainty is positive and shrinks with a bigger catalogue.
assert num(src + "x = info.bSigma;") > 0
big = " ".join(["4.2"] * 40 + ["5.0"] * 10 + ["6.0"] * 2)
src_big = f"[b, info] = seisstats([{big}], 10, 'Mc', 4.0); "
assert num(src_big + "x = info.bSigma;") < num(src + "x = info.bSigma;")
# Maximum-curvature Mc picks the modal bin: most events at 4.2.
src = f"[b, info] = seisstats([{big}], 10); "
assert abs(num(src + "x = info.mc;") - 4.2) < 1e-9
# Omori fit recovers p=1, c=0.01 from exact quantile times of the
# Omori law on [0, 30] days (t_i from the inverse CDF at (i-0.5)/40).
times = ("0.0011 0.0035 0.0065 0.0101 0.0146 0.0201 0.0267 0.0349 "
         "0.0448 0.0570 0.0718 0.0899 0.1121 0.1391 0.1722 0.2126 "
         "0.2619 0.3221 0.3957 0.4856 0.5955 0.7297 0.8936 1.0938 "
         "1.3384 1.6372 2.0023 2.4482 2.9930 3.6585 4.4714 5.4645 "
         "6.6777 8.1598 9.9703 12.1820 14.8838 18.1844 22.2164 27.1419")
src = (f"[b, info] = seisstats([{big}], 10, 'Mc', 4.0, "
       f"'TimesDays', [{times}]); ")
assert abs(num(src + "x = info.omoriP;") - 1.0) < 0.25
assert 0.001 < num(src + "x = info.omoriCDays;") < 0.1
assert num(src + "x = info.omoriK;") > 0
# Without times, Omori fields are NaN.
src = "[b, info] = seisstats([4 4 4 5 6], 10, 'Mc', 4.0); "
assert math.isnan(num(src + "x = info.omoriP;"))
expect_error("[b, info] = seisstats([4 5], 10);")
expect_error("[b, info] = seisstats([4 4 4 5 11], 10);")
expect_error("[b, info] = seisstats([4 4 4 5 6], 0);")
expect_error("[b, info] = seisstats([4 4 4 5 6], 10, 'Mc', 9.0);")
expect_error("[b, info] = seisstats([4 4 4 5 6], 10, 'TargetMag', 12);")
print("phase 668 seisstats: all tests passed")
