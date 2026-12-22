#!/usr/bin/env python3
"""Phase 730 tests: softrobot. Hand-computed expected values."""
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


# Straight segment along z.
src = "[tip, info] = softrobot([1 0 0]); "
assert abs(num(src + "x = tip(3);") - 1) < 1e-12
assert abs(num(src + "x = tip(1);")) < 1e-12
# Quarter bend: kappa = pi/2, L = 1: tip x = z = (1-cos)/kappa
# and sin/kappa with theta = pi/2, both 2/pi.
src2 = "[tip, info] = softrobot([1 pi/2 0]); "
assert abs(num(src2 + "x = tip(1);") - 2 / math.pi) < 1e-12
assert abs(num(src2 + "x = tip(3);") - 2 / math.pi) < 1e-12
assert abs(num(src2 + "x = info.tipAngle;") - math.pi / 2) < 1e-12
# Half bend: theta = pi, tip x = 2/kappa = 2/pi, z = 0.
src3 = "[tip, info] = softrobot([1 pi 0]); "
assert abs(num(src3 + "x = tip(1);") - 2 / math.pi) < 1e-12
assert abs(num(src3 + "x = tip(3);")) < 1e-12
# Bending plane phi = pi/2 bends toward +y instead.
src4 = "[tip, info] = softrobot([1 pi/2 pi/2]); "
assert abs(num(src4 + "x = tip(2);") - 2 / math.pi) < 1e-12
assert abs(num(src4 + "x = tip(1);")) < 1e-12
# Tendon drive: L=1, r=0.05, tendons 0.9/1.1 give
# kappa = (1.1-0.9)/(2*0.05*1) = 2.
src5 = ("[tip, info] = softrobot([1 0 0], 'TendonLengths', "
        "[0.9 1.1], 'TendonRadius', 0.05); ")
assert abs(num(src5 + "x = info.curvatures(1);") - 2) < 1e-12
assert abs(num(src5 + "x = tip(1);")
           - (1 - math.cos(2)) / 2) < 1e-12
# Compliant deflection: straight arm, tip force F=0.3 in x,
# EI = 1, L = 1: cantilever deflection F L^3/(3EI) = 0.1.
src6 = ("[tip, info] = softrobot([1 0 0], 'TipForce', [0.3 0 0], "
        "'BendingStiffness', 1); ")
assert abs(num(src6 + "x = tip(1);") - 0.1) < 0.005
assert num(src6 + "x = tip(3);") < 1
# Two segments compose: straight then quarter bend of length 1
# after a straight metre: tip (2/pi, 0, 1 + 2/pi).
src7 = "[tip, info] = softrobot([1 0 0; 1 pi/2 0]); "
assert abs(num(src7 + "x = tip(1);") - 2 / math.pi) < 1e-12
assert abs(num(src7 + "x = tip(3);") - (1 + 2 / math.pi)) < 1e-12
expect_error("softrobot([0 1 0]);")
expect_error("softrobot([1 0 0], 'TipForce', [1 0 0]);")
expect_error("softrobot([1 0]);")
print("phase 730 softrobot: all tests passed")
