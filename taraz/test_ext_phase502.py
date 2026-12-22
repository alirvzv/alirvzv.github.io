#!/usr/bin/env python3
"""Phase 502 tests: retrial.

Hand formula for M/M/1 retrial (from the balance equations):
L = (rho + lambda^2/(mu*theta)) / (1-rho), probBusy = rho.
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


for lam, mu, theta in [(1, 2, 1), (2, 3, 0.5), (0.8, 1, 2), (3, 5, 0.2)]:
    e = env(f"[p, s] = retrial({lam}, {mu}, {theta});")
    rho = lam / mu
    want_l = (rho + lam ** 2 / (mu * theta)) / (1 - rho)
    assert abs(field(e, "L") - want_l) < 1e-8, (lam, mu, theta)
    assert abs(field(e, "busyServers") - rho) < 1e-9
    assert abs(field(e, "orbitMean") - (want_l - rho)) < 1e-8
    assert abs(field(e, "W") - want_l / lam) < 1e-8
    assert abs(e["p"].sum() - 1.0) < 1e-10

# Fast retrials recover the ordinary M/M/1: L -> rho/(1-rho) = 1.
e = env("[p, s] = retrial(1, 2, 100000);")
assert abs(field(e, "L") - 1.0) < 1e-3
# Slow retrials inflate the orbit far beyond M/M/1.
e_slow = env("[p, s] = retrial(1, 2, 0.05);")
assert field(e_slow, "L") > 10 * field(e, "L")

# Two servers: flow conservation forces mean busy = lambda/mu, and
# immediate service is likelier than with one server at same load.
e2 = env("[p, s] = retrial(2, 2, 1, 2);")
e1 = env("[p, s] = retrial(2, 4, 1, 1);")
assert abs(field(e2, "busyServers") - 1.0) < 1e-9
assert field(e2, "probImmediate") > field(e1, "probImmediate")
assert abs(field(e2, "utilization") - 0.5) < 1e-9

expect_error("retrial(3, 2, 1);")       # unstable
expect_error("retrial(1, 2, 0);")       # theta=0: orbit never retries
expect_error("retrial(1, 2, 1, 0);")
print("test_ext_phase502: OK")
