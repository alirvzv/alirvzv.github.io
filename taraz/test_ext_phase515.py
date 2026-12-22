#!/usr/bin/env python3
"""Phase 515 tests: markovreliability. Hand-solved chains."""
import math

import numpy as np
from scipy.linalg import expm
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


# Single component: Ainf=mu/(lam+mu)=0.8, MTTF=1/lam=50,
# A(t)=0.8+0.2 exp(-0.1 t), R(t)=exp(-0.02 t), downtime=1/mu=12.5.
e = env("[A, s, t] = markovreliability(1, 1, 0.02, 0.08, [0 10 50]);")
assert abs(float(e["A"][0, 0]) - 0.8) < 1e-12
assert abs(field(e, "MTTF") - 50) < 1e-9
assert abs(field(e, "meanDowntime") - 12.5) < 1e-9
assert np.allclose(e["t"][:, 1],
                   0.8 + 0.2 * np.exp(-0.1 * e["t"][:, 0]), atol=1e-10)
assert np.allclose(e["t"][:, 2], np.exp(-0.02 * e["t"][:, 0]),
                   atol=1e-10)

# Two parallel, one crew, lam=mu=1: stationary (2/5,2/5,1/5) over
# i=0,1,2, so Ainf=3/5; MTTF=2 by hand (see module design notes).
e = env("[A, s, t] = markovreliability(2, 1, 1, 1, [0 0.5 2]);")
assert abs(float(e["A"][0, 0]) - 0.6) < 1e-12
assert abs(field(e, "MTTF") - 2.0) < 1e-10
# Reliability from the absorbing sub-generator built independently.
q_sub = np.array([[-2.0, 1.0], [2.0, -2.0]])  # states i=1,2
for row in e["t"]:
    want_r = expm(q_sub * row[0])[1].sum() if row[0] > 0 else 1.0
    assert abs(row[2] - want_r) < 1e-10
    assert row[1] >= row[2] - 1e-12     # availability >= reliability

# More repair crews help; stricter k hurts.
e1 = env("[A, s] = markovreliability(4, 2, 0.1, 0.5, 10, 1);")
e4 = env("[A, s] = markovreliability(4, 2, 0.1, 0.5, 10, 4);")
e_k4 = env("[A, s] = markovreliability(4, 4, 0.1, 0.5, 10, 4);")
assert float(e4["A"][0, 0]) > float(e1["A"][0, 0])
assert float(e_k4["A"][0, 0]) < float(e4["A"][0, 0])
assert field(e4, "MTTF") > field(e1, "MTTF")

# No repair: availability 0, MTTF of 2-parallel lam=1 is
# 1/2 + 1/1 = 1.5 (first failure at rate 2, then rate 1).
e = env("[A, s, t] = markovreliability(2, 1, 1, 0, [1 5]);")
assert float(e["A"][0, 0]) == 0.0
assert abs(field(e, "MTTF") - 1.5) < 1e-10
assert math.isinf(field(e, "meanDowntime"))
# A(t)=R(t) without repair: 2exp(-t)-exp(-2t).
assert np.allclose(e["t"][:, 1], e["t"][:, 2], atol=1e-10)
assert np.allclose(e["t"][:, 2],
                   2 * np.exp(-e["t"][:, 0]) - np.exp(-2 * e["t"][:, 0]),
                   atol=1e-10)

expect_error("markovreliability(2, 3, 1, 1, 10);")
expect_error("markovreliability(2, 1, 0, 1, 10);")
expect_error("markovreliability(2, 1, 1, 1, -5);")
print("test_ext_phase515: OK")
