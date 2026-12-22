#!/usr/bin/env python3
"""Phase 531 tests: npv2. Hand-computed expected values."""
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

# No tax, no inflation: -1000 + 600/1.1 + 600/1.21.
expected = -1000 + 600 / 1.1 + 600 / 1.21
assert abs(num("[v, info] = npv2(0.1, [-1000 600 600]); x = v;")
           - expected) < 1e-9
# Inflation alone cancels exactly (Fisher): same NPV at f = 5%.
src = "[v, info] = npv2(0.1, [-1000 600 600], 'Inflation', 0.05); "
assert abs(num(src + "x = v;") - expected) < 1e-9
assert abs(num(src + "x = info.nominalRate;") - 0.155) < 1e-12
# Tax 30% with depreciation 500/yr, no inflation: after-tax flows
# 600 - 0.3*(600-500) = 570 each year.
src = ("[v, info] = npv2(0.1, [-1000 600 600], 'TaxRate', 0.3, "
       "'Depreciation', [0 500 500]); ")
assert abs(num(src + "x = v;")
           - (-1000 + 570 / 1.1 + 570 / 1.21)) < 1e-9
after = val(src + "x = info.afterTaxCashflows;", "x").ravel()
assert list(after) == [-1000.0, 570.0, 570.0]
tax = val(src + "x = info.taxPaid;", "x").ravel()
assert list(tax) == [0.0, 30.0, 30.0]
# Scalar depreciation applies to every year after t=0: same result.
src2 = ("[v, info] = npv2(0.1, [-1000 600 600], 'TaxRate', 0.3, "
        "'Depreciation', 500); x = v;")
assert abs(num(src2) - (-1000 + 570 / 1.1 + 570 / 1.21)) < 1e-9
# Tax with inflation: nominal flow 600*1.05=630, tax 0.3*(630-500)=39,
# after tax 591, discounted at nominal 15.5% for year 1 (one year only).
src = ("[v, info] = npv2(0.1, [-1000 600], 'Inflation', 0.05, "
       "'TaxRate', 0.3, 'Depreciation', [0 500]); ")
assert abs(num(src + "x = v;") - (-1000 + 591 / 1.155)) < 1e-9
# Discounted payback: cumulative crosses during year 2.
src = "[v, info] = npv2(0.1, [-1000 600 600]); "
payback = num(src + "x = info.discountedPayback;")
assert abs(payback - (1 + (1000 - 600 / 1.1) / (600 / 1.21))) < 1e-9
# Profitability index = PV inflows / PV outflows.
assert abs(num(src + "x = info.profitabilityIndex;")
           - (600 / 1.1 + 600 / 1.21) / 1000) < 1e-9
# Never pays back: Inf.
src = "[v, info] = npv2(0.1, [-1000 100 100]); x = info.discountedPayback;"
assert num(src) == float("inf")
expect_error("[v, info] = npv2(-1, [-1000 600]);")
expect_error("[v, info] = npv2(0.1, [-1000 600], 'TaxRate', 1.5);")
expect_error("[v, info] = npv2(0.1, [-1000 600], 'Depreciation', "
             "[0 1 2]);")
expect_error("[v, info] = npv2(0.1, [-1000 600], 'Bogus', 1);")
print("phase 531 npv2: all tests passed")
