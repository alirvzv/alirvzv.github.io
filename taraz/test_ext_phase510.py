#!/usr/bin/env python3
"""Phase 510 tests: acceleratedlife, known-truth synthetic data."""
import math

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


def quantile_sample(eta, beta, n):
    u = (np.arange(1, n + 1) - 0.5) / n
    return eta * (-np.log(1 - u)) ** (1 / beta)


def fmt(v):
    return "[" + " ".join(f"{x:.6f}" for x in np.ravel(v)) + "]"


# Arrhenius truth: log eta = -5 + 5000/T, beta=2.
# eta(350)=exp(9.2857), eta(400)=exp(7.5), eta(450)=exp(6.1111),
# eta(300)=exp(11.6667); AF(450->300)=exp(5000(1/300-1/450)).
stress, times = [], []
for temp in (350, 400, 450):
    eta_t = math.exp(-5 + 5000 / temp)
    stress += [temp] * 60
    times.append(quantile_sample(eta_t, 2.0, 60))
times = np.concatenate(times)
src = (f"[e, b, s, t] = acceleratedlife({fmt(stress)}, {fmt(times)},"
       f" ones(1,180), 300);")
envv = env(src)
eta_use, beta = float(envv["e"][0, 0]), float(envv["b"][0, 0])
assert abs(beta - 2.0) < 0.15, beta
assert abs(math.log(eta_use) - (-5 + 5000 / 300)) < 0.25, eta_use
s = envv["s"].data[0][0]
assert abs(float(s["b"][0, 0]) - 5000) < 400
assert bool(s["extrapolated"][0, 0]) is True
ci = s["ciEtaUse"][0]
assert ci[0] < eta_use < ci[1]
# Table acceleration factor for the 450 K row.
row450 = envv["t"][envv["t"][:, 0] == 450][0]
assert abs(math.log(row450[2]) - 5000 * (1 / 300 - 1 / 450)) < 0.2

# Inverse power truth: eta = 1e6 * stress^-2, beta=1.5, use=5.
stress, times = [], []
for lev in (10, 20, 40):
    stress += [lev] * 60
    times.append(quantile_sample(1e6 * lev ** -2, 1.5, 60))
times = np.concatenate(times)
src = (f"[e, b, s, t] = acceleratedlife({fmt(stress)}, {fmt(times)},"
       f" ones(1,180), 5, 'power');")
envv = env(src)
assert abs(float(envv["b"][0, 0]) - 1.5) < 0.12
assert abs(math.log(float(envv["e"][0, 0]))
           - math.log(1e6 / 25)) < 0.25
assert abs(float(envv["s"].data[0][0]["b"][0, 0]) + 2.0) < 0.15

expect_error("acceleratedlife([400 400 400], [1 2 3], [1 1 1], 300);")
expect_error("acceleratedlife([400 450], [1 2], [1 0], 300);")
expect_error("acceleratedlife([400 450 450], [1 2 3], [1 1 1], 300,"
             " 'eyring');")
print("test_ext_phase510: OK")
