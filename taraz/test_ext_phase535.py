#!/usr/bin/env python3
"""Phase 535 tests: depreciation. Hand/IRS-table expected values."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def dep(src):
    return val(src + "x = dep;", "x").ravel()


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Straight line: (10000-1000)/5 = 1800/yr, book ends at salvage.
src = "[dep, info] = depreciation(10000, 1000, 5, 'straight'); "
assert list(dep(src)) == [1800.0] * 5
book = val(src + "x = info.bookValue;", "x").ravel()
assert book[-1] == 1000.0
# Sum of years digits, life 4: weights 4,3,2,1 over 10 of 10000.
src = "[dep, info] = depreciation(10000, 0, 4, 'syd'); "
assert list(dep(src)) == [4000.0, 3000.0, 2000.0, 1000.0]
# Double declining with switch, cost 10000 salvage 0 life 5:
# y1 4000 (BV 6000), y2 2400 (3600), y3 1440 (2160),
# y4 max(DB 864, SL 2160/2=1080) = 1080 (1080), y5 1080.
src = "[dep, info] = depreciation(10000, 0, 5, 'declining'); "
assert list(dep(src)) == [4000.0, 2400.0, 1440.0, 1080.0, 1080.0]
# Declining respects salvage floor: cost 10000 salvage 2000 life 5
# y1 4000 (6000), y2 2400 (3600), y3 max(1440, 1600/3) = 1440 (2160),
# y4 max(864, 160/2=80) capped at BV-salvage = 160, y5 0.
src = "[dep, info] = depreciation(10000, 2000, 5, 'declining'); "
d = dep(src)
assert list(d) == [4000.0, 2400.0, 1440.0, 160.0, 0.0]
# Units of production: basis 9000 over units [100 300 600].
src = ("[dep, info] = depreciation(10000, 1000, 3, 'units', "
       "'Units', [100 300 600]); ")
assert list(dep(src)) == [900.0, 2700.0, 5400.0]
# MACRS 5-year IRS percentages: 20, 32, 19.2, 11.52, 11.52, 5.76.
src = "[dep, info] = depreciation(10000, 0, 5, 'macrs'); "
expected = [2000, 3200, 1920, 1152, 1152, 576]
assert all(abs(x - e) < 1e-9 for x, e in zip(dep(src), expected))
assert abs(num(src + "x = info.totalDepreciation;") - 10000) < 1e-9
# MACRS 3-year IRS: 33.33, 44.45, 14.81, 7.41 (percent, rounded).
src = "[dep, info] = depreciation(10000, 0, 3, 'macrs'); "
expected = [3333, 4445, 1481, 741]
assert all(abs(x - e) < 2 for x, e in zip(dep(src), expected))
# MACRS 7-year IRS: 14.29, 24.49, 17.49, 12.49, 8.93, 8.92, 8.93, 4.46.
src = "[dep, info] = depreciation(10000, 0, 7, 'macrs'); "
expected = [1429, 2449, 1749, 1249, 893, 892, 893, 446]
assert all(abs(x - e) < 2 for x, e in zip(dep(src), expected))
# MACRS 15-year is 150% DB: first years 5.00%, 9.50%, 8.55%.
src = "[dep, info] = depreciation(10000, 0, 15, 'macrs'); "
d = dep(src)
assert len(d) == 16
assert abs(d[0] - 500) < 1e-9 and abs(d[1] - 950) < 1e-9
assert abs(d[2] - 855) < 1e-9
assert abs(sum(d) - 10000) < 1e-6
expect_error("[dep, info] = depreciation(10000, 500, 5, 'macrs');")
expect_error("[dep, info] = depreciation(10000, 0, 4, 'macrs');")
expect_error("[dep, info] = depreciation(10000, 10000, 5, 'straight');")
expect_error("[dep, info] = depreciation(10000, 0, 3, 'units');")
print("phase 535 depreciation: all tests passed")
