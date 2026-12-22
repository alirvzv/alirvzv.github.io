#!/usr/bin/env python3
"""Phase 570 tests: valueengineering. Hand-computed value indices."""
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

# Cost [60 30 10] shares [.6 .3 .1]; importance [50 30 20] shares
# [.5 .3 .2]. Value indices [5/6, 1, 2]; mismatch [.1, 0, -.1];
# potential saving at target=total: item1 60-50=10, others 0.
src = "[table, info] = valueengineering([60 30 10], [50 30 20]); "
table = val(src + "x = table;", "x")
assert table.shape == (3, 7)
assert list(table[:, 0]) == [1, 2, 3]            # mismatch order
assert np.allclose(table[:, 2], [0.6, 0.3, 0.1])
assert np.allclose(table[:, 3], [0.5, 0.3, 0.2])
assert np.allclose(table[:, 4], [5 / 6, 1.0, 2.0])
assert np.allclose(table[:, 6], [10, 0, 0])
assert abs(float(val(src + "x = info.totalPotentialSaving;", "x")[0, 0])
           - 10) < 1e-9
assert float(val(src + "x = info.overCostedCount;", "x")[0, 0]) == 1
assert float(val(src + "x = info.worstItem;", "x")[0, 0]) == 1

# Target cost 90 against total 100: gap 10, reduction 10%.
# Aligned costs 90*[.5 .3 .2] = [45 27 18]; savings [15 3 0] = 18.
src = ("[table, info] = valueengineering([60 30 10], [50 30 20], "
       "'TargetCost', 90); ")
assert abs(float(val(src + "x = info.targetGap;", "x")[0, 0]) - 10) < 1e-9
assert abs(float(val(src + "x = info.requiredReductionPct;", "x")[0, 0])
           - 10) < 1e-9
assert abs(float(val(src + "x = info.totalPotentialSaving;", "x")[0, 0])
           - 18) < 1e-9

# Alternatives: costs [100 80], scores [[8 6],[7 9]], weights [.6 .4]
# -> weighted scores [7.2, 7.8], value [0.072, 0.0975], best is 2.
src = ("[table, info] = valueengineering([60 30 10], [50 30 20], "
       "'AltCost', [100 80], 'AltScore', [8 6; 7 9], "
       "'CriteriaWeights', [0.6 0.4]); ")
alt = val(src + "x = info.altTable;", "x")
assert np.allclose(alt[:, 1], [7.2, 7.8])
assert np.allclose(alt[:, 2], [0.072, 0.0975])
assert np.allclose(alt[:, 3], [2, 1])
assert float(val(src + "x = info.bestAlternative;", "x")[0, 0]) == 2

# Perfectly aligned cost and importance: all value indices 1,
# no saving, nothing over-costed.
src = "[table, info] = valueengineering([50 30 20], [5 3 2]); "
table = val(src + "x = table;", "x")
assert np.allclose(table[:, 4], [1, 1, 1])
assert abs(float(val(src + "x = info.totalPotentialSaving;", "x")[0, 0])) < 1e-9
assert float(val(src + "x = info.overCostedCount;", "x")[0, 0]) == 0

expect_error("[t, i] = valueengineering([60 30], [50 30 20]);")
expect_error("[t, i] = valueengineering([0 0], [1 1]);")
expect_error("[t, i] = valueengineering([60 30], [50 30], 'AltCost', [10 20]);")
expect_error("[t, i] = valueengineering([60 -30], [50 30]);")
print("phase 570 valueengineering: all tests passed")
