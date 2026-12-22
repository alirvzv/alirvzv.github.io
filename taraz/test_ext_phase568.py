#!/usr/bin/env python3
"""Phase 568 tests: costaccounting + jobcost. Textbook hand example."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Beg WIP 200 (mat 100%, conv 60%), started 1000, completed 900,
# end WIP 300 (mat 100%, conv 40%). Costs beg [2000 1800],
# current [10000 9000]; total to account 22800.
# Weighted: EU mat 1200 rate 10; EU conv 1020 rate 10800/1020.
#   completed 900*(10+10.5882)=18529.41, end 4270.59.
# FIFO: EU mat 1000 rate 10; EU conv 80+700+120=900 rate 10.
#   completed 3800 + 800 + 14000 = 18600, end 4200.
args = "([200 1000 900 300], [1 0.6; 1 0.4], [2000 1800; 10000 9000])"
src = f"[table, info] = costaccounting{args}; "
w = val(src + "x = info.weighted;", "x")
assert np.allclose(w[:, 0], [1200, 1020])
assert np.allclose(w[:, 1], [10, 10800 / 1020])
assert abs(w[:, 2].sum() - 18529.411764705882) < 1e-6
assert abs(w[:, 3].sum() - 4270.588235294118) < 1e-6
f = val(src + "x = info.fifo;", "x")
assert np.allclose(f[:, 0], [1000, 900])
assert np.allclose(f[:, 1], [10, 10])
assert abs(f[:, 2].sum() - 18600) < 1e-9
assert abs(f[:, 3].sum() - 4200) < 1e-9
# Both methods account for the same 22800.
assert abs(w[:, 2].sum() + w[:, 3].sum() - 22800) < 1e-6
assert abs(f[:, 2].sum() + f[:, 3].sum() - 22800) < 1e-9
assert abs(float(val(src + "x = info.totalToAccount;", "x")[0, 0])
           - 22800) < 1e-9

src = f"[table, info] = costaccounting{args[:-1]}, 'Method', 'fifo'); "
assert val(src + "x = info.method;", "x") == "fifo"
assert abs(float(val(src + "x = info.costCompleted;", "x")[0, 0])
           - 18600) < 1e-9
assert abs(float(val(src + "x = info.unitCostCompleted;", "x")[0, 0])
           - 18600 / 900) < 1e-9

# No beginning WIP: both methods coincide.
src = ("[table, info] = costaccounting([0 500 400 100], [0 0; 1 0.5], "
       "[0 0; 4000 2250]); ")
w = val(src + "x = info.weighted;", "x")
f = val(src + "x = info.fifo;", "x")
assert np.allclose(w, f)
# EU mat 500 rate 8; EU conv 450 rate 5; completed 400*13=5200.
assert abs(float(val(src + "x = info.costCompleted;", "x")[0, 0])
           - 5200) < 1e-9

# Job cost, departmental rates: dept1 20000/1000=20 x base 100 = 2000;
# dept2 9000/300=30 x base 50 = 1500. Total 5000+3000+3500=11500,
# unit cost over 100 units = 115.
src = ("[sheet, info] = jobcost(5000, 3000, [100 50], [20000 9000], "
       "[1000 300], 'Units', 100, 'ActualOverhead', 3800); ")
sheet = val(src + "x = sheet;", "x")
assert np.allclose(sheet[:, 2], [20, 30])
assert np.allclose(sheet[:, 3], [2000, 1500])
assert abs(float(val(src + "x = info.totalCost;", "x")[0, 0]) - 11500) < 1e-9
assert abs(float(val(src + "x = info.unitCost;", "x")[0, 0]) - 115) < 1e-9
# Actual 3800 vs applied 3500 -> under-applied by 300.
assert abs(float(val(src + "x = info.overheadVariance;", "x")[0, 0])
           - 300) < 1e-9
assert bool(val(src + "x = info.departmental;", "x")[0, 0]) is True

# Plantwide rate: 50000/10000 = 5 per base unit, base 200 -> 1000.
src = "[sheet, info] = jobcost(1000, 500, 200, 50000, 10000); "
assert abs(float(val(src + "x = info.appliedOverhead;", "x")[0, 0])
           - 1000) < 1e-9
assert abs(float(val(src + "x = info.totalCost;", "x")[0, 0]) - 2500) < 1e-9
assert bool(val(src + "x = info.departmental;", "x")[0, 0]) is False

expect_error("[t, i] = costaccounting([200 1000 900 200], [1 0.6; 1 0.4], "
             "[2000 1800; 10000 9000]);")              # units unbalanced
expect_error("[t, i] = costaccounting([0 500 400 100], [0 0; 1 1.5], "
             "[0 0; 4000 2250]);")                     # pct > 1
expect_error("[s, i] = jobcost(1, 1, [1 2], 100, [10 10 10]);")
expect_error("[s, i] = jobcost(1, 1, 10, 100, 0);")
print("phase 568 costaccounting: all tests passed")
