"""Phase 237 tests: sixsigma."""
import math
import numpy as np
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def close(a, b, tol=1e-9):
    assert np.allclose(np.asarray(a, dtype=float),
                       np.asarray(b, dtype=float), atol=tol, rtol=0), (a, b)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# 50 defects, 1000 units, 10 opportunities: DPU=0.05, p=0.005,
# DPMO=5000, yield/opp=0.995, FPY=exp(-0.05), Z=Phi^-1(0.995)=2.57583.
e = env("[t, s] = sixsigma(50, 1000, 10);")
close(e["t"][0, :4], [0.05, 5000, 0.995, math.exp(-0.05)])
close(e["t"][0, 4], [2.5758293035489004], tol=1e-9)
close(e["t"][0, 5], [4.0758293035489], tol=1e-9)

# The textbook anchor: 3.4 DPMO is sigma level 6 with the 1.5 shift.
e = env("[t, s] = sixsigma(3.4, 1000000, 1);")
close(e["t"][0, 1], [3.4])
close(e["t"][0, 5], [6.0], tol=2e-3)

# No shift: Z alone.
e = env("t = sixsigma(50, 1000, 10, 0);")
close(e["t"][0, 5], e["t"][0, 4])

# Zero defects: DPMO 0, perfect yield, infinite sigma level.
e = env("t = sixsigma(0, 1000, 10);")
close(e["t"][0, :4], [0, 0, 1, 1])
assert np.isinf(e["t"][0, 5])

# Vectorised with scalar broadcast.
e = env("t = sixsigma([50 25], 1000, 10);")
close(e["t"][:, 1], [5000, 2500])

expect_error("sixsigma(50, 0, 10);")
expect_error("sixsigma(-1, 1000, 10);")
expect_error("sixsigma(20000, 1000, 10);")
expect_error("sixsigma(50, 1000, 0);")
print("test_ext_phase237: OK")
