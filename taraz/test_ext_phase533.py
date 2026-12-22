#!/usr/bin/env python3
"""Phase 533 tests: benefitcost. Hand-computed expected values."""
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

# PV benefits = 660/1.1 + 660/1.21 = 600 + 545.4545 = 1145.4545;
# PV costs = 1000; BCR = 1.1454545, net PV = 145.4545.
src = "[bcr, info] = benefitcost(0.1, [0 660 660], [1000 0 0]); "
assert abs(num(src + "x = bcr;") - 1145.4545454545455 / 1000) < 1e-9
assert abs(num(src + "x = info.netPV;") - 145.4545454545455) < 1e-9
assert num(src + "x = info.recommended;") == 1
# Salvage 121 at end of year 2 adds 121/1.21 = 100 to PV benefits.
src = ("[bcr, info] = benefitcost(0.1, [0 660 660], [1000 0 0], "
       "'Salvage', 121); ")
assert abs(num(src + "x = info.pvBenefits;") - 1245.4545454545455) < 1e-9
# Two mutually exclusive alternatives at rate 0:
# A: cost 100, benefit 150 (BCR 1.5, net 50)
# B: cost 300, benefit 390 (BCR 1.3, net 90) -> B wins on net PV;
# incremental BCR = (390-150)/(300-100) = 1.2 > 1 confirms B.
src = ("[bcr, info] = benefitcost(0, [150; 390], [100; 300]); ")
bcr = val(src + "x = bcr;", "x").ravel()
assert abs(bcr[0] - 1.5) < 1e-12 and abs(bcr[1] - 1.3) < 1e-12
assert num(src + "x = info.recommended;") == 2
inc = val(src + "x = info.incrementalBCR;", "x").ravel()
assert len(inc) == 1 and abs(inc[0] - 1.2) < 1e-12
order = val(src + "x = info.costOrder;", "x").ravel()
assert list(order) == [1.0, 2.0]
# Incremental BCR below 1 keeps the cheaper alternative:
# A net 50, B benefit 330 net 30, incremental (330-150)/200 = 0.9.
src = "[bcr, info] = benefitcost(0, [150; 330], [100; 300]); "
assert num(src + "x = info.recommended;") == 1
inc = val(src + "x = info.incrementalBCR;", "x").ravel()
assert abs(inc[0] - 0.9) < 1e-12
# All net PV negative: recommend none (0), acceptable all false.
src = "[bcr, info] = benefitcost(0, [50; 80], [100; 100]); "
assert num(src + "x = info.recommended;") == 0
acc = val(src + "x = info.acceptable;", "x").ravel()
assert list(acc) == [False, False]
expect_error("[bcr, info] = benefitcost(0.1, [0 -5], [100 0]);")
expect_error("[bcr, info] = benefitcost(0.1, [0 5], [0 0]);")
expect_error("[bcr, info] = benefitcost(0.1, [0 5 6], [100 0]);")
print("phase 533 benefitcost: all tests passed")
