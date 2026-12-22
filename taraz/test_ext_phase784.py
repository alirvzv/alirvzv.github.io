#!/usr/bin/env python3
"""Phase 784 tests: vasicek + cir bond prices.

Independent references: with sigma=0 both models collapse to the
deterministic rate path r(t) = theta + (r0-theta)exp(-kappa t), so
price = exp(-theta*T - (r0-theta)*B); short-maturity yield tends to
r0; long-maturity Vasicek yield tends to theta - sigma^2/(2k^2);
CIR checked against a fine Euler Monte Carlo with fixed seed.
"""
import math

import numpy as np

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["price"][0, 0].real), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


r0, kappa, theta, T = 0.03, 0.5, 0.05, 5.0
B = (1 - math.exp(-kappa * T)) / kappa
det_price = math.exp(-theta * T - (r0 - theta) * B)
for name in ("vasicek", "cir"):
    price, info = run(
        f"[price, info] = {name}({r0}, {kappa}, {theta}, 0, {T});")
    assert abs(price - det_price) < 1e-12, (name, price)
    assert abs(field(info, "B") - B) < 1e-15
    assert abs(field(info, "meanRate")
               - (theta + (r0 - theta)
                  * math.exp(-kappa * T))) < 1e-15
# Face scaling and yield identity.
price, info = run("[price, info] = vasicek(0.03, 0.5, 0.05, 0.01,"
                  " 5, 100);")
assert abs(price - 100 * math.exp(-5 * field(info, "yield"))) < 1e-10
assert 0.03 < field(info, "yield") < 0.05
# Short maturity: yield -> r0.  Long: -> theta - sigma^2/(2k^2).
_, info = run("[price, info] = vasicek(0.03, 0.5, 0.05, 0.01,"
              " 0.01);")
assert abs(field(info, "yield") - 0.03) < 0.001
_, info = run("[price, info] = vasicek(0.03, 0.5, 0.05, 0.01, 100);")
assert abs(field(info, "yield")
           - (0.05 - 0.0001 / 0.5)) < 0.002
# CIR vs Monte Carlo (Euler, full truncation, fixed seed).
sigma = 0.08
price, info = run(f"[price, info] = cir({r0}, {kappa}, {theta},"
                  f" {sigma}, {T});")
rng = np.random.default_rng(4)
n_paths, steps = 60000, 500
dt = T / steps
r = np.full(n_paths, r0)
integral = np.zeros(n_paths)
for _ in range(steps):
    integral += r * dt
    r = np.maximum(
        r + kappa * (theta - r) * dt
        + sigma * np.sqrt(np.maximum(r, 0)) * math.sqrt(dt)
        * rng.standard_normal(n_paths), 0.0)
mc = float(np.exp(-integral).mean())
mc_se = float(np.exp(-integral).std(ddof=1) / math.sqrt(n_paths))
assert abs(price - mc) < 4 * mc_se + 0.002, (price, mc, mc_se)
assert field(info, "fellerSatisfied") == 1.0
_, info = run("[price, info] = cir(0.03, 0.1, 0.02, 0.3, 5);")
assert field(info, "fellerSatisfied") == 0.0
expect_error("[price, info] = vasicek(0.03, 0, 0.05, 0.01, 5);")
expect_error("[price, info] = cir(-0.01, 0.5, 0.05, 0.08, 5);")
expect_error("[price, info] = cir(0.03, 0.5, 0.05, 0.08, 0);")
print("phase 784 vasicek+cir: all tests passed")
