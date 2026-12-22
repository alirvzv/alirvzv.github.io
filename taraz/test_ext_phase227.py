#!/usr/bin/env python3
"""Phase 227 tests: mcint importance sampling. Hand-computed."""
import numpy as np
from mr import run_source, EvalError

def env(src):
    return run_source(src).env

def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Constant integrand, uniform proposal: every contribution is
# 3 / (1/2) = 6 on [0,2], so est = 6 exactly and se = 0.
e = env("[est,se]=mcint(@(x) 3*ones(size(x)),0,2,'N',500,'Seed',7);")
assert e["est"][0, 0] == 6.0 and e["se"][0, 0] == 0.0

# Integral of exp(-x) on [0,Inf) = 1. With exponential proposal
# rate 1, f/g = 1 for every sample: est = 1, se = 0 exactly.
e = env("[est,se,info]=mcint(@(x) exp(-x),0,inf,'N',500,"
        "'Seed',3,'Proposal','exponential');")
assert abs(e["est"][0, 0] - 1.0) < 1e-12, e["est"]
assert e["se"][0, 0] < 1e-12
assert e["info"].data[0][0]["proposal"] == "exponential"
assert abs(e["info"].data[0][0]["ess"][0, 0] - 500) < 1e-6

# Integral of x^2 on [0,1] = 1/3; fixed seed, estimate within a
# few standard errors, and the same seed reproduces it exactly.
src = "[est,se]=mcint(@(x) x.^2,0,1,'N',20000,'Seed',42);"
e1, e2 = env(src), env(src)
assert e1["est"][0, 0] == e2["est"][0, 0]
assert abs(e1["est"][0, 0] - 1/3) < 4 * e1["se"][0, 0] + 1e-3
assert 0 < e1["se"][0, 0] < 0.01

# Truncnorm proposal on a peaked integrand: integral of the
# standard normal pdf over [-1,1] = 0.6826894921.
e = env("[est,se]=mcint(@(x) exp(-x.^2/2)/sqrt(2*pi),-1,1,"
        "'N',20000,'Seed',5,'Proposal','truncnorm',"
        "'Mu',0,'Sigma',1);")
assert abs(e["est"][0, 0] - 0.6826894921) < 4 * e["se"][0, 0] + 1e-3

expect_error("mcint(@(x) x,1,1);")                    # a < b required
expect_error("mcint(@(x) x,0,1,'N',5);")              # N too small
expect_error("mcint(@(x) x,0,inf);")                  # uniform, infinite
expect_error("mcint(@(x) x,0,1,'Proposal','bogus');")
expect_error("mcint(@(x) x,0,1,'Proposal','truncnorm','Sigma',0);")
print("phase227 ok")
