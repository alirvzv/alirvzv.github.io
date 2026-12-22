"""Phase 234 tests: spcrule."""
import numpy as np
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def close(a, b, tol=1e-12):
    assert np.allclose(np.asarray(a, dtype=float),
                       np.asarray(b, dtype=float), atol=tol, rtol=0), (a, b)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Rule 1 only.
e = env("[f, z, s] = spcrule([0.2 -0.1 3.5 0.1], 0, 1);")
close(e["f"][:, 0], [0, 0, 1, 0])
close(e["s"].data[0][0]["counts"], [[1, 0, 0, 0]])
close(e["s"].data[0][0]["firstViolation"], [[3, 0, 0, 0]])

# Rule 2: two of three beyond +2 sigma, flagged at the third point.
e = env("f = spcrule([2.5 0 2.6], 0, 1);")
close(e["f"][:, 1], [0, 0, 1])
close(e["f"][:, 0], [0, 0, 0])

# Opposite sides do not trigger rule 2.
e = env("f = spcrule([2.5 0 -2.6], 0, 1);")
close(e["f"][:, 1], [0, 0, 0])

# Rule 3: four of five beyond +1 sigma.
e = env("f = spcrule([1.5 1.6 0 1.7 1.8], 0, 1);")
close(e["f"][:, 2], [0, 0, 0, 0, 1])

# Rule 4: eight in a row above the centre line; the ninth also flags.
e = env("[f, z, s] = spcrule(0.5*ones(1,9), 0, 1);")
close(e["f"][:, 3], [0, 0, 0, 0, 0, 0, 0, 1, 1])
close(e["s"].data[0][0]["firstViolation"], [[0, 0, 0, 8]])

# A point on the centre line breaks the run; mu/sigma scaling works:
# x=25 with mu=10, sigma=5 is z=3, not beyond 3 sigma.
e = env("[f, z] = spcrule([25 10 26], 10, 5);")
close(e["z"], [[3, 0, 3.2]])
close(e["f"][:, 0], [0, 0, 1])

# In-control alternating points: nothing fires.
e = env("[f, z, s] = spcrule([0.5 -0.5 0.4 -0.4 0.3 -0.3], 0, 1);")
close(e["f"], np.zeros((6, 4)))
close(e["s"].data[0][0]["outOfControl"], [[0]])

expect_error("spcrule([1 2 3], 0, 0);")
expect_error("spcrule([1 NaN 3], 0, 1);")
expect_error("spcrule([1 2], [0 1], 1);")
print("test_ext_phase234: OK")
