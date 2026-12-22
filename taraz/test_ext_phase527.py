#!/usr/bin/env python3
"""Phase 527 tests: oc_curve. Hand-computed / reference values."""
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

# Single plan n=80 c=2: Pa(0.05)=0.23062 (binomial CDF by hand
# tables); AOQ without lot = Pa*p.
src = "[tbl, info] = oc_curve(80, 2, 0.05); "
assert abs(num(src + "x = tbl(1,2);") - 0.23062) < 1e-4
assert abs(num(src + "x = tbl(1,3);") - 0.05 * 0.23062) < 1e-5
# AOQL for this plan ~0.0171 near p=0.028 (grid maximization).
assert abs(num(src + "x = info.AOQL;") - 0.01711) < 5e-4
assert abs(num(src + "x = info.pAtAOQL;") - 0.028) < 0.01
# OC points ordered: p95 < p50 < p10.
assert (num(src + "x = info.pPa95;") < num(src + "x = info.pPa50;")
        < num(src + "x = info.pPa10;"))
# Rectifying inspection, N=1000: ATI = 80 + (1-Pa)*920.
srcl = "[tbl, info] = oc_curve(80, 2, 0.05, 'LotSize', 1000); "
pa = num(srcl + "x = tbl(1,2);")
assert abs(num(srcl + "x = tbl(1,4);") - (80 + (1 - pa) * 920)) < 1e-6
assert abs(num(srcl + "x = tbl(1,3);") - pa * 0.05 * 0.92) < 1e-9
# Double plan [50 1 4 50 4] at p=0.05: Pa=0.48201, ASN=74.05
# (direct binomial sum).
srcd = "[tbl, info] = oc_curve([50 1 4 50 4], 0.05); "
assert abs(num(srcd + "x = tbl(1,2);") - 0.48201) < 1e-4
assert abs(num(srcd + "x = tbl(1,5);") - 74.05) < 0.1
# Pa decreasing in p.
srcg = "[tbl, info] = oc_curve(80, 2, [0.01 0.05 0.1]); "
tbl = val(srcg + "x = tbl;", "x")
assert tbl[0, 1] > tbl[1, 1] > tbl[2, 1]
expect_error("[t, i] = oc_curve(80, 80, 0.05);")
expect_error("[t, i] = oc_curve([50 4 1 50 4], 0.05);")
expect_error("[t, i] = oc_curve(80, 2, 1.5);")
print("phase 527 oc_curve: all tests passed")
