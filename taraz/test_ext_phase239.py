"""Phase 239 tests: simopt."""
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


# Means 10 vs 7, sd sqrt(2/3) each, se sqrt(1/6); gap 3 with
# se_diff sqrt(1/3) gives z=5.196, PCS ~ 1, clearly separated.
e = env("[b, t, s] = simopt([10 11 9 10; 7 8 6 7]);")
close(e["b"], [[1]])
close(e["t"][:, 0], [10, 7])
close(e["t"][:, 1], [math.sqrt(2 / 3)] * 2)
close(e["t"][:, 5], [0, 3])
d = e["s"].data[0][0]
assert d["approxPCS"][0, 0] > 0.999999
close(d["separated"], [[1]])
close(d["delta"], [[3]])

# Minimisation flips the winner.
e = env("[b, t, s] = simopt([10 11 9 10; 7 8 6 7], 'min');")
close(e["b"], [[2]])
close(e["t"][:, 5], [3, 0])

# Identical alternatives: PCS = 0.5, not separated.
e = env("[b, t, s] = simopt([5 6 4 5; 5 6 4 5]);")
close(e["s"].data[0][0]["approxPCS"], [[0.5]])
close(e["s"].data[0][0]["separated"], [[0]])

# Explicit delta/alpha: required replications grow as delta shrinks.
e1 = env("[b, t] = simopt([10 11 9 10; 9 10 8 9], 'max', 1, 0.05);")
e2 = env("[b, t] = simopt([10 11 9 10; 9 10 8 9], 'max', 0.1, 0.05);")
assert np.all(e2["t"][:, 7] > e1["t"][:, 7])
# h = z_0.95 = 1.6449, sd = sqrt(2/3): (1.6449*0.8165/0.1)^2 = 180.3
close(e2["t"][:, 7], [181, 181])

expect_error("simopt([1 2 3]);")
expect_error("simopt([1; 2]);")
expect_error("simopt([1 2; 3 4], 'bogus');")
expect_error("simopt([1 2; 3 4], 'max', -1);")
print("test_ext_phase239: OK")
