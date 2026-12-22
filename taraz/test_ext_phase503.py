#!/usr/bin/env python3
"""Phase 503 tests: vacationqueue.

Multiple exponential vacations: Fuhrmann-Cooper decomposition gives
L = rho/(1-rho) + lambda/gamma exactly, probBusy = rho.
"""
import numpy as np
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def field(e, name):
    return float(e["s"].data[0][0][name][0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


for lam, mu, gamma in [(1, 2, 1), (2, 3, 0.5), (0.8, 1, 2)]:
    e = env(f"[p, s] = vacationqueue({lam}, {mu}, {gamma});")
    rho = lam / mu
    assert abs(field(e, "L") - (rho / (1 - rho) + lam / gamma)) < 1e-8
    assert abs(field(e, "probBusy") - rho) < 1e-9
    assert abs(field(e, "probVacation") - (1 - rho)) < 1e-9
    assert abs(field(e, "probIdle")) < 1e-12
    assert abs(e["p"].sum() - 1.0) < 1e-10

# Single vacation: server sometimes idles waiting, so L is strictly
# between the plain M/M/1 value and the multiple-vacation value.
e_m = env("[p, s] = vacationqueue(1, 2, 1, 'multiple');")
e_s = env("[p, s] = vacationqueue(1, 2, 1, 'single');")
assert 1.0 < field(e_s, "L") < field(e_m, "L")
assert field(e_s, "probIdle") > 0
assert abs(field(e_s, "probBusy") - 0.5) < 1e-9
assert abs(field(e_s, "probBusy") + field(e_s, "probVacation")
           + field(e_s, "probIdle") - 1.0) < 1e-9

# Very short vacations recover M/M/1: L -> rho/(1-rho) = 1.
e = env("[p, s] = vacationqueue(1, 2, 100000, 'multiple');")
assert abs(field(e, "L") - 1.0) < 1e-3

expect_error("vacationqueue(2, 2, 1);")
expect_error("vacationqueue(1, 2, 1, 'double');")
expect_error("vacationqueue(1, 2, -1);")
print("test_ext_phase503: OK")
