#!/usr/bin/env python3
"""Phase 840 tests: bedqueue.

Oracles: precomputed Erlang-C values (a=40 needs 50 beds for
Pw<=0.1, 48 for 0.2), the M/M/1 reduction Pw=rho, and minimality
(one bed fewer must breach the target -- checked by tightening
the target to just under the achieved Pw).
"""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["beds"][0, 0].real), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# a = 8*5 = 40 Erlangs.
beds, info = run("[beds, info] = bedqueue(8, 5, 0.1);")
assert beds == 50
assert abs(field(info, "offeredLoad") - 40) < 1e-12
assert abs(field(info, "occupancy") - 0.8) < 1e-12
assert abs(field(info, "probWait") - 0.08695254952676601) < 1e-9
assert abs(field(info, "probBlocking") - 0.018690671109632243) \
    < 1e-9
assert abs(field(info, "meanWait")
           - 0.08695254952676601 * 5 / 10) < 1e-9
assert field(info, "bedsFor85") == 48

beds, info = run("[beds, info] = bedqueue(8, 5, 0.2);")
assert beds == 48
assert field(info, "probWait") <= 0.2
# Minimality: demand Pw just below what 48 beds achieve (0.156)
# and the answer must grow beyond 48.
beds2, _ = run("[beds, info] = bedqueue(8, 5, 0.15);")
assert beds2 > 48

# M/M/1: a = 0.5, target 0.6 -> 1 bed, Pw = rho = 0.5,
# mean wait = Pw*LOS/(c-a) = 0.5*2/0.5 = 2.
beds, info = run("[beds, info] = bedqueue(0.25, 2, 0.6);")
assert beds == 1
assert abs(field(info, "probWait") - 0.5) < 1e-12
assert abs(field(info, "meanWait") - 2) < 1e-12
assert abs(field(info, "occupancy") - 0.5) < 1e-12

# Default target is 0.1.
beds, info = run("[beds, info] = bedqueue(8, 5);")
assert beds == 50
assert abs(field(info, "targetWaitProb") - 0.1) < 1e-12

expect_error("[beds, info] = bedqueue(0, 5);")
expect_error("[beds, info] = bedqueue(8, -5);")
expect_error("[beds, info] = bedqueue(8, 5, 1.5);")
expect_error("[beds, info] = bedqueue(8);")
print("phase 840 bedqueue: all tests passed")
