#!/usr/bin/env python3
"""Phase 519 tests: capability2. Hand-computed / reference values."""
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

# x mean 10, MRbar=9/7, sigmaW=(9/7)/1.128, s=1.30931.
# Cp=12/(6*sigmaW)=1.7547, Pp=12/(6*s)=1.5275, Cpk=Cp (centered).
src = "[idx, info] = capability2([8 9 10 11 12 9 10 11], 4, 16); "
assert abs(num(src + "x = info.mean;") - 10) < 1e-12
assert abs(num(src + "x = info.sigmaWithin;") - (9 / 7) / 1.128) < 1e-9
assert abs(num(src + "x = idx(1);") - 1.75467) < 1e-4
assert abs(num(src + "x = idx(2);") - num(src + "x = idx(1);")) < 1e-9
assert abs(num(src + "x = idx(4);") - 1.52753) < 1e-4
assert num(src + "x = info.ppmObserved;") == 0
# Expected ppm overall: 2*Phi(-6/1.30931)*1e6 ~ 4.6.
assert 3 < num(src + "x = idx(7);") < 7
# Cpk CI brackets Cpk; Cp CI brackets Cp.
ci = val(src + "x = info.CpkCI;", "x")
assert ci[0, 0] < 1.75467 < ci[0, 1]
# Subgroups [[9 10 11],[10 11 12]]: Rbar=2, sigmaW=2/1.693=1.18133,
# mean 10.5, Cpk=(16-10.5)/(3*1.18133)=1.55192.
srcg = "[idx, info] = capability2([9 10 11; 10 11 12], 4, 16); "
assert abs(num(srcg + "x = info.sigmaWithin;") - 2 / 1.693) < 1e-9
assert abs(num(srcg + "x = info.Cpk;") - 1.55192) < 1e-4
assert num(srcg + "x = info.subgroupSize;") == 3
# One-sided: only USL; Cp is NaN, Cpk = Cpu.
src1 = "[idx, info] = capability2([8 9 10 11 12], [], 16); "
assert math.isnan(num(src1 + "x = idx(1);"))
assert abs(num(src1 + "x = info.Cpk;") - num(src1 + "x = info.Cpu;")) < 1e-12
# Cpm penalizes off-target: target 12 < mean distance -> Cpm < Cp.
srct = "[idx, info] = capability2([8 9 10 11 12 9 10 11], 4, 16, 'Target', 12); "
assert num(srct + "x = idx(3);") < num(srct + "x = idx(1);")
# Percentile indices finite and positive for this sample.
assert num(src + "x = info.CpPercentile;") > 0
expect_error("[i, f] = capability2([1 2 3], 16, 4);")
expect_error("[i, f] = capability2([1 2 3], [], []);")
expect_error("[i, f] = capability2([5 5 5], 4, 16);")
print("phase 519 capability2: all tests passed")
