#!/usr/bin/env python3
"""Phase 844 tests: farrington + wastewater.

Oracles: constant baseline gives threshold mu+z*sqrt(mu*(1+1/n))
by hand; wastewater arithmetic and a pure exponential trend.
"""
import math

from mr import run_source, EvalError


def run(src, var):
    env = run_source(src).env
    return env[var][0], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# 30 days of exactly 10, then a spike of 30. window=21, guard=3:
# baseline mu=10, var=0 -> phi=1, threshold =
# 10 + 2.3263*sqrt(10*(1+1/21)) = 17.54. Spike alarms, flat
# days do not.
counts = " ".join(["10"] * 30 + ["30"])
alarms, info = run(f"[alarms, info] = farrington([{counts}], "
                   "21, 3, 0.01);", "alarms")
assert alarms[-1] == 1
assert alarms[:-1].sum() == 0
assert field(info, "alarmCount") == 1
assert list(info["alarmDays"][0]) == [31.0]
expect_thr = 10 + 2.3263478740408408 * math.sqrt(10 * (1 + 1 / 21))
assert abs(info["threshold"][0][-1] - expect_thr) < 1e-9
assert abs(info["expected"][0][-1] - 10) < 1e-12
assert math.isnan(info["expected"][0][0])

# A mild rise to 15 stays under the same threshold: no alarm.
counts = " ".join(["10"] * 30 + ["15"])
alarms, info = run(f"[alarms, info] = farrington([{counts}], "
                   "21, 3, 0.01);", "alarms")
assert alarms.sum() == 0
assert info["alarmDays"].shape[1] == 0

# Overdispersed baseline raises the threshold (phi > 1):
# alternating 0/20 has mu=10, var~105 -> phi~10.5, threshold
# far above the Poisson one, so 30 no longer alarms.
counts = " ".join(["0", "20"] * 15 + ["30"])
alarms, info = run(f"[alarms, info] = farrington([{counts}], "
                   "21, 3, 0.01);", "alarms")
assert info["threshold"][0][-1] > 30
assert alarms[-1] == 0

# Wastewater hand arithmetic: conc 100 copies/L, flow 5e6 L/day,
# pop 2e5 -> load 5e8, per100k = 5e8/2e5*1e5 = 2.5e8.
per100k, info = run("[per100k, info] = wastewater([100 100], "
                    "5000000, 200000, 100000000);", "per100k")
assert abs(per100k[0] - 2.5e8) < 1
assert abs(info["totalLoad"][0][0] - 5e8) < 1
# prevalence = 5e8/(2e5*1e8) = 2.5e-5.
assert abs(info["prevalence"][0][0] - 2.5e-5) < 1e-12
assert abs(field(info, "growthRate")) < 1e-12

# Exponential growth doubling every 3 days: slope = ln2/3.
conc = [100 * 2 ** (t / 3) for t in range(14)]
vec = "[" + " ".join(f"{v:.10g}" for v in conc) + "]"
per100k, info = run(f"[per100k, info] = wastewater({vec}, "
                    "1000000, 100000);", "per100k")
assert abs(field(info, "doublingTime") - 3) < 1e-6
assert abs(field(info, "growthRate") - math.log(2) / 3) < 1e-9
assert info["prevalence"].shape[1] == 0

expect_error("[alarms, info] = farrington([1 2 3], 21, 3);")
expect_error("[alarms, info] = farrington(ones(1, 40), 3, 1);")
expect_error("[per100k, info] = wastewater([1 2], [1 2 3], 100);")
expect_error("[per100k, info] = wastewater([1 -2], 10, 100);")
print("phase 844 farrington+wastewater: all tests passed")
