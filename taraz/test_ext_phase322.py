#!/usr/bin/env python3
"""Phase 322 tests: robustdesign. Hand-computed 2x2 factorial."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Factor A shifts mean 10 -> 20, factor B halves spread.
# Combos (A,B): (1,1) reps 9,11 mean10 var1; (1,2) 9.5,10.5
# mean10 var0.25; (2,1) 19,21 mean20 var1; (2,2) 19.5,20.5
# mean20 var0.25. Target 10: best is (1,2), loss 0.25.
src = ("[best, info] = robustdesign("
       "[9 11; 9.5 10.5; 19 21; 19.5 20.5], "
       "[1 1; 1 2; 2 1; 2 2], 10); ")
best = val(src + "x = best;", "x").ravel()
assert list(best) == [1, 2]
assert abs(float(val(src + "x = info.predMean;", "x")[0, 0])
           - 10) < 1e-12
assert abs(float(val(src + "x = info.predVar;", "x")[0, 0])
           - 0.25) < 1e-12
assert abs(float(val(src + "x = info.predLoss;", "x")[0, 0])
           - 0.25) < 1e-12
sn = val(src + "x = info.sn;", "x").ravel()
assert abs(sn[0] - 10 * math.log10(100 / 1)) < 1e-12   # 20 dB
assert abs(sn[1] - 10 * math.log10(100 / 0.25)) < 1e-12
loss = val(src + "x = info.loss;", "x").ravel()
assert abs(loss[2] - (1 + 100)) < 1e-12
bt = val(src + "x = info.bestTested;", "x").ravel()
assert list(bt) == [1, 2]
# Target 20 flips A: best (2,2).
src2 = ("[best, info] = robustdesign("
        "[9 11; 9.5 10.5; 19 21; 19.5 20.5], "
        "[1 1; 1 2; 2 1; 2 2], 20); ")
assert list(val(src2 + "x = best;", "x").ravel()) == [2, 2]
# Untested-combination prediction: only 3 of 4 combos run, the
# additive model still predicts (1,2) loss 0.25 and picks it.
src3 = ("[best, info] = robustdesign("
        "[9 11; 19 21; 19.5 20.5], [1 1; 2 1; 2 2], 10); ")
# Means 10,20,20 grand 50/3; A effects: A1 -20/3, A2 +10/3;
# B effects: B1 (10+20)/2-50/3 = -5/3, B2 20-50/3 = +10/3.
# predMean(1,2) = 50/3-20/3+10/3 = 40/3. logvar: 0,0,log.25;
# grand log.25/3; A1 eff -log.25/3... predVar(1,2) computed:
lv = math.log(0.25)
grand_v = lv / 3
effA1 = 0 - grand_v
effB2 = lv - grand_v
pred_var = math.exp(grand_v + effA1 + effB2)
pred_loss = pred_var + (40 / 3 - 10) ** 2
best3 = list(val(src3 + "x = best;", "x").ravel())
# Compare against tested losses 1, 101, 100.25: (1,2) loss ~11.4
# loses to tested (1,1) loss 1, so best must be (1,1).
assert pred_loss > 1 and best3 == [1, 1]
expect_error("b = robustdesign([9; 11], [1; 2], 10);")
expect_error("b = robustdesign([9 9; 11 12], [1; 2], 10);")
expect_error("b = robustdesign([9 11; 10 12], [1; 2; 3], 10);")
print("phase 322 robustdesign: all tests passed")
