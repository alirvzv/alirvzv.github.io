#!/usr/bin/env python3
"""Phase 512 tests: warranty. Exponential closed forms.

beta=1, eta=1000, W=500, cost=100: renewing M(W)=W/eta=0.5;
free1 F=1-exp(-0.5); prorata refund fraction
1-(eta/W)(1-exp(-W/eta)) = 1-2(1-exp(-0.5)).
"""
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


e = env("[c, s, t] = warranty(1, 1000, 500, 100, 'free');")
assert abs(float(e["c"][0, 0]) - 50.0) < 0.05
assert abs(field(e, "expectedClaims") - 0.5) < 5e-4
assert abs(field(e, "probClaim") - (1 - math.exp(-0.5))) < 1e-12
# Renewal table for exponential lifetimes is the line t/eta.
assert np.allclose(e["t"][:, 2], e["t"][:, 0] / 1000, atol=2e-3)
assert np.allclose(e["t"][:, 1], 1 - np.exp(-e["t"][:, 0] / 1000),
                   atol=1e-12)

e = env("[c, s] = warranty(1, 1000, 500, 100, 'free1');")
assert abs(float(e["c"][0, 0]) - 100 * (1 - math.exp(-0.5))) < 1e-10

e = env("[c, s] = warranty(1, 1000, 500, 100, 'prorata');")
want = 100 * (1 - 2 * (1 - math.exp(-0.5)))
assert abs(float(e["c"][0, 0]) - want) < 0.01

# Wear-out (beta=2): renewals exceed the first-claim probability,
# and a longer warranty costs more under every mode.
for mode in ("free", "free1", "prorata"):
    e1 = env(f"[c, s] = warranty(2, 3000, 1000, 250, '{mode}');")
    e2 = env(f"[c, s] = warranty(2, 3000, 2000, 250, '{mode}');")
    assert float(e2["c"][0, 0]) > float(e1["c"][0, 0]) > 0
e = env("[c, s] = warranty(2, 3000, 2000, 250, 'free');")
assert field(e, "renewalAtW") > field(e, "probClaim")
# Mean life beta=2: eta*Gamma(1.5)=eta*sqrt(pi)/2.
assert abs(field(e, "meanLife") - 3000 * math.sqrt(math.pi) / 2) < 1e-9

expect_error("warranty(0, 1000, 500, 100);")
expect_error("warranty(2, 1000, 500, 100, 'lifetime');")
expect_error("warranty(2, 1000, -500, 100);")
print("test_ext_phase512: OK")
