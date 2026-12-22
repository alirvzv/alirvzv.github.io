#!/usr/bin/env python3
"""Phase 942 tests: chaostest.  Deterministic faults have
hand-computed deviations."""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return bool(env["ok"][0, 0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Robust: averaging shrugs off small noise.
ok, info = run(
    "[ok, info] = chaostest(@(x) sum(x)/numel(x), "
    "[10 10 10; 20 20 20], 'Faults', {'noise'}, 'Sigma', "
    "0.01, 'Seed', 1, 'Tol', 0.1);")
assert ok
assert float(info["failRates"][0, 0]) == 0
assert info["faultNames"].data[0] == ["noise"]

# Fragile: division with every coordinate dropped out is 0/0.
ok, info = run(
    "[ok, info] = chaostest(@(x) x(1)/x(2), [10 2; 9 3], "
    "'Faults', {'dropout'}, 'Prob', 1, 'Trials', 5);")
assert not ok
assert float(info["failRates"][0, 0]) == 1
assert math.isinf(float(info["maxDev"][0, 0]))
assert field(info, "worstFailRate") == 1

# Bias, hand-computed: base sums 3 and 7, biased 5 and 9,
# deviations 2/4 = 0.5 and 2/8 = 0.25, mean 0.375.
ok, info = run(
    "[ok, info] = chaostest(@(x) sum(x), [1 2; 3 4], "
    "'Faults', {'bias'}, 'Bias', 1, 'Trials', 3, 'Tol', 0.1);")
assert not ok
assert abs(float(info["meanDev"][0, 0]) - 0.375) < 1e-12
assert abs(float(info["maxDev"][0, 0]) - 0.5) < 1e-12
ok, info = run(
    "[ok, info] = chaostest(@(x) sum(x), [1 2; 3 4], "
    "'Faults', {'bias'}, 'Bias', 1, 'Trials', 3, 'Tol', 0.6);")
assert ok and float(info["failRates"][0, 0]) == 0

# Stuck sensor: outputs 1,1,1 against base 1,2,3.
ok, info = run(
    "[ok, info] = chaostest(@(x) x(1), [1; 2; 3], "
    "'Faults', {'stuck'}, 'Trials', 2, 'Tol', 0.1);")
assert not ok
expected_mean = (0 + 1 / 3 + 0.5) / 3
assert abs(float(info["meanDev"][0, 0]) - expected_mean) < 1e-12
# Delay: outputs 1,1,2 against base 1,2,3.
ok, info = run(
    "[ok, info] = chaostest(@(x) x(1), [1; 2; 3], "
    "'Faults', {'delay'}, 'Trials', 2, 'Tol', 0.1);")
assert not ok
expected_mean = (0 + 1 / 3 + 0.25) / 3
assert abs(float(info["meanDev"][0, 0]) - expected_mean) < 1e-12

# NaN injection into a plain sum always fails.
ok, info = run(
    "[ok, info] = chaostest(@(x) sum(x), [1 2; 3 4], "
    "'Faults', {'nan'}, 'Prob', 1, 'Trials', 3);")
assert not ok and float(info["failRates"][0, 0]) == 1

# MaxFailRate: half-probability dropout of a single coordinate
# fails sometimes but not always; allowing any rate passes.
src = ("[ok, info] = chaostest(@(x) x(1), [10], 'Faults', "
       "{'dropout'}, 'Prob', 0.5, 'Trials', 100, 'Seed', 1, "
       "'Tol', 0.1);")
ok, info = run(src)
rate = float(info["failRates"][0, 0])
assert 0 < rate < 1, rate
assert not ok
ok, info = run(src.replace("'Tol', 0.1",
                           "'Tol', 0.1, 'MaxFailRate', 1"))
assert ok
# Determinism under the same seed.
ok2, info2 = run(src)
assert float(info2["failRates"][0, 0]) == rate

expect_error(
    "[ok, info] = chaostest(@(x) x, [1], 'Faults', {'boom'});")
expect_error(
    "[ok, info] = chaostest(@(x) x(2), [1; 2]);")
expect_error("[ok, info] = chaostest(3, [1]);")
print("phase 942 chaostest: all tests passed")
