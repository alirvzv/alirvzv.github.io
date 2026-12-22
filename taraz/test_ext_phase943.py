#!/usr/bin/env python3
"""Phase 943 tests: loadtest.  Deterministic cases exact;
M/M/c simulation checked against Erlang-C theory computed
independently here."""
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


def erlang_c_wait(lam, mu, c):
    a = lam / mu
    terms = [a ** k / math.factorial(k) for k in range(c)]
    last = a ** c / math.factorial(c) * c / (c - a)
    prob_wait = last / (sum(terms) + last)
    return prob_wait, prob_wait / (c * mu - lam)


# Deterministic: arrival every 1, service 0.5, never queues.
ok, info = run(
    "[ok, info] = loadtest(1, 2, 1, 'N', 10, 'Arrival', "
    "'constant', 'Service', 'constant');")
assert ok and field(info, "stable") == 1
assert field(info, "meanWait") == 0
assert field(info, "meanResp") == 0.5
assert field(info, "p95Resp") == 0.5
assert field(info, "maxQueue") == 0
assert field(info, "nDropped") == 0
# Span first arrival to last departure is 9.5.
assert abs(field(info, "simTime") - 9.5) < 1e-12
assert abs(field(info, "utilization") - 5 / 9.5) < 1e-12
assert abs(field(info, "throughput") - 10 / 9.5) < 1e-12
assert field(info, "littleResidual") < 1e-12

# Loss system: capacity 1, arrival every 0.5, service 1.
# Arrivals at 0, .5, 1, 1.5, 2: accepted 0, 1, 2; dropped 2.
ok, info = run(
    "[ok, info] = loadtest(2, 1, 1, 'N', 5, 'Arrival', "
    "'constant', 'Service', 'constant', 'Capacity', 1);")
assert field(info, "nAccepted") == 3
assert field(info, "nDropped") == 2
assert abs(field(info, "dropRate") - 0.4) < 1e-12
assert field(info, "meanResp") == 1
assert field(info, "utilization") == 1

# M/M/1: lambda 8, mu 10.  Theory: P(wait) = 0.8,
# mean wait 0.4, mean response 0.5.
ok, info = run(
    "[ok, info] = loadtest(8, 10, 1, 'N', 100000, 'Seed', 1);")
prob_wait, mean_wait = erlang_c_wait(8, 10, 1)
assert abs(field(info, "analyticProbWait") - prob_wait) < 1e-12
assert abs(field(info, "analyticWait") - mean_wait) < 1e-12
assert abs(field(info, "meanWait") - mean_wait) \
    < 0.1 * mean_wait
assert abs(field(info, "meanResp") - 0.5) < 0.05
assert abs(field(info, "probWait") - 0.8) < 0.02
assert abs(field(info, "utilization") - 0.8) < 0.02
assert field(info, "littleResidual") < 1e-9

# M/M/2: lambda 18, mu 10.
ok, info = run(
    "[ok, info] = loadtest(18, 10, 2, 'N', 100000, "
    "'Seed', 1);")
prob_wait, mean_wait = erlang_c_wait(18, 10, 2)
assert abs(field(info, "analyticWait") - mean_wait) < 1e-12
assert abs(field(info, "meanWait") - mean_wait) \
    < 0.15 * mean_wait
assert abs(field(info, "rho") - 0.9) < 1e-12

# Overload: unstable, utilisation pinned at 1, queue explodes.
ok, info = run(
    "[ok, info] = loadtest(12, 10, 1, 'N', 20000, 'Seed', 1);")
assert not ok and field(info, "stable") == 0
assert field(info, "utilization") > 0.99
assert field(info, "maxQueue") > 1000
assert math.isinf(field(info, "analyticWait"))

# SLO on p95 response: M/M/1 lambda 5 mu 10 has p95 about
# -ln(0.05)/5 = 0.599, inside SLO 1 and outside SLO 0.3.
ok, info = run(
    "[ok, info] = loadtest(5, 10, 1, 'N', 20000, 'Seed', 1, "
    "'SLO', 1);")
assert ok and field(info, "p95Resp") < 1
ok, info = run(
    "[ok, info] = loadtest(5, 10, 1, 'N', 20000, 'Seed', 1, "
    "'SLO', 0.3);")
assert not ok

# Bursty arrivals and lognormal service run and stay finite.
ok, info = run(
    "[ok, info] = loadtest(5, 10, 2, 'N', 5000, 'Seed', 3, "
    "'Arrival', 'bursty', 'Service', 'lognormal', "
    "'ServiceCV', 2);")
assert field(info, "nArrivals") == 5000
assert math.isfinite(field(info, "meanResp"))
assert field(info, "meanResp") > 0

expect_error("[ok, info] = loadtest(0, 10, 1);")
expect_error("[ok, info] = loadtest(5, 10, 0);")
expect_error(
    "[ok, info] = loadtest(5, 10, 1, 'Arrival', 'wild');")
print("phase 943 loadtest: all tests passed")
