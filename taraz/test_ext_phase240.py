"""Phase 240 tests: riskvar."""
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


# Losses [-.10 -.05 0 .05 .10], alpha=0.8: historical VaR is the
# interpolated 80% quantile 0.06, CVaR = mean loss >= 0.06 = 0.10.
# mu=0, sigma=sqrt(0.00625)=0.0790569, z_0.8=0.8416212:
# normal VaR = 0.066536, CVaR = sigma*phi(z)/0.2 = 0.110665.
e = env("[t, s] = riskvar([-0.10 -0.05 0 0.05 0.10], 0.8);")
close(e["t"][0, 0], [0.8])
close(e["t"][0, 1], [0.06])
close(e["t"][0, 2], [0.10])
close(e["t"][0, 3], [0.066536], tol=1e-6)
close(e["t"][0, 4], [0.110665], tol=1e-6)
close(e["t"][0, 5], [1])
close(e["s"].data[0][0]["sigma"], [[math.sqrt(0.00625)]])
close(e["s"].data[0][0]["maxLoss"], [[0.10]])

# CVaR >= VaR in both methods, and both grow with alpha.
e = env("t = riskvar([-0.08 -0.03 -0.01 0.01 0.02 0.03 0.05 "
        "-0.02 0.04 -0.05], [0.9 0.95 0.99]);")
assert e["t"].shape == (3, 6)
assert np.all(e["t"][:, 2] >= e["t"][:, 1])
assert np.all(e["t"][:, 4] >= e["t"][:, 3])
assert np.all(np.diff(e["t"][:, 1]) >= 0)
assert np.all(np.diff(e["t"][:, 3]) > 0)

# All gains: VaR is negative (a gain even in the tail).
e = env("t = riskvar([0.01 0.02 0.03 0.04 0.05], 0.8);")
assert e["t"][0, 1] < 0

# Default alpha 0.95.
e = env("t = riskvar([-0.10 -0.05 0 0.05 0.10]);")
close(e["t"][0, 0], [0.95])

expect_error("riskvar([0.01 -0.02 0.03]);")
expect_error("riskvar([-0.10 -0.05 0 0.05 0.10], 1);")
expect_error("riskvar([-0.10 -0.05 0 0.05 0.10], 0.4);")
print("test_ext_phase240: OK")
