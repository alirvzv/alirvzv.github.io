#!/usr/bin/env python3
"""Phase 501 tests: queueingexact. Hand-computed values."""
import math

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


# M/M/1, rho=1/2: p(n)=2^-(n+1), L=1, W=1/lambda*... L=rho/(1-rho)=1.
e = env("[p, s] = queueingexact(2, 4, 1);")
assert abs(e["p"][0, 0] - 0.5) < 1e-12
assert abs(e["p"][0, 3] - 0.0625) < 1e-12
assert abs(field(e, "L") - 1.0) < 1e-10
assert abs(field(e, "W") - 0.5) < 1e-10
assert abs(field(e, "blocking")) < 1e-15
assert abs(field(e, "probWait") - 0.5) < 1e-10

# M/M/1/1 (pure loss): blocking = rho/(1+rho) with rho=2 -> 2/3,
# throughput = lambda/3, utilisation = 2/3.
e = env("[p, s] = queueingexact(4, 2, 1, 1);")
assert abs(field(e, "blocking") - 2 / 3) < 1e-12
assert abs(field(e, "throughput") - 4 / 3) < 1e-12
assert abs(field(e, "utilization") - 2 / 3) < 1e-12
assert abs(field(e, "probWait")) < 1e-15

# Erlang B, c=K=2, offered a=1: B=(1/2)/(1+1+1/2)=0.2.
e = env("[p, s] = queueingexact(1, 1, 2, 2);")
assert abs(field(e, "blocking") - 0.2) < 1e-12
assert abs(e["p"].sum() - 1.0) < 1e-12

# M/M/2 infinite, a=1, rho=1/2: Erlang C by hand:
# p0 = [1 + 1 + (1/2)/(1-1/2)]^-1 = 1/3; Pw = p0*(1/2)/(1-1/2)=1/3.
# Lq = Pw*rho/(1-rho) = 1/3; L = Lq + a = 4/3.
e = env("[p, s, t] = queueingexact(2, 2, 2);")
assert abs(field(e, "p0") - 1 / 3) < 1e-10
assert abs(field(e, "probWait") - 1 / 3) < 1e-10
assert abs(field(e, "Lq") - 1 / 3) < 1e-10
assert abs(field(e, "L") - 4 / 3) < 1e-10
assert abs(t_cdf := e["t"][-1, 2] - 1.0) < 1e-12

# Finite K with rho>1 is stable; Little's law must hold exactly and
# throughput = c*mu*utilisation.
e = env("[p, s] = queueingexact(10, 3, 3, 12);")
assert 0 < field(e, "blocking") < 1
assert abs(field(e, "L") - field(e, "lambdaEff") * field(e, "W")) < 1e-9
assert abs(field(e, "throughput")
           - 3 * 3 * field(e, "utilization")) < 1e-9

expect_error("queueingexact(4, 2, 1);")          # rho=2, infinite
expect_error("queueingexact(1, 1, 3, 2);")       # K<c
expect_error("queueingexact(-1, 1, 1);")
expect_error("queueingexact(1, 1, 1.5);")
print("test_ext_phase501: OK")
