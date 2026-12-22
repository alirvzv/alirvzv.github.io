#!/usr/bin/env python3
"""Phase 452 tests: supplychainsim. Hand-computed first periods."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# One echelon, lead 1, safety 0, window 2, demand [10 0 0 0]:
# initial stock 2*10 = 20. Period 1: sell 10, forecast 10, level 20,
# order 10. Period 2: arrival restores 20, demand 0, forecast 5,
# level 10, no order. Then forecasts 0. Orders [10;0;0;0], and the
# order variance equals the demand variance (bullwhip 1).
src = ("[ord, info] = supplychainsim([10 0 0 0], 1, 0, 2); "
       "x = [info.bullwhip info.fillRate info.avgInventory];")
r = run_source(src)
assert list(r.env["ord"].ravel()) == [10, 0, 0, 0]
assert list(r.env["x"].ravel()) == [1, 1, 17.5]   # stock 10,20,20,20
# Two echelons, leads [1 2], safety 5, window 3. Initial stock:
# retailer 2*10+5 = 25, wholesaler 3*10+5 = 35.
# Period 1 (demand 10): retailer sells to 15, level 25, orders 10;
# wholesaler sells to 25, level 35, orders 10.
# Period 2 (demand 12): retailer restocked to 25, sells to 13,
# forecast 11, level 27, orders 14; wholesaler sells 14 to 11,
# forecast 12, level 41, position 11+10 outstanding, orders 20.
src2 = ("[ord, info] = supplychainsim("
        "[10 12 9 11 10 13 8 12 10 11], [1 2], 5, 3); "
        "x = [info.bullwhip info.fillRate];")
r2 = run_source(src2)
assert list(r2.env["ord"][0]) == [10, 10]
assert list(r2.env["ord"][1]) == [14, 20]
bw = r2.env["x"].ravel()
assert bw[0] > 1 and bw[1] > bw[0]      # bullwhip grows upstream
assert bw[2] == 1                       # fill rate
# Constant demand: forecasts settle, orders equal demand, no bullwhip.
src3 = ("[ord, info] = supplychainsim([5 5 5 5 5 5], [1 1], 0, 3); "
        "x = info.bullwhip;")
r3 = run_source(src3)
assert list(r3.env["ord"][-1]) == [5, 5]
assert list(r3.env["x"].ravel()) == [1, 1]
expect_error("[ord, info] = supplychainsim([5 -1], 1, 0);")
expect_error("[ord, info] = supplychainsim([5 5], 0, 0);")
expect_error("[ord, info] = supplychainsim([5 5], [1 2], [1 2 3]);")
print("phase 452 supplychainsim: all tests passed")
