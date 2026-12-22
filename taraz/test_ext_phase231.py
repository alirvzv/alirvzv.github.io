"""Phase 231 tests: abcclass."""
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


# Hand case: total 100, cumulative shares .5 .8 .9 .95 .98 1; the item
# crossing a threshold stays in the higher class.
e = env("[cls, table, s] = abcclass([50 30 10 5 3 2]);")
close(e["cls"], [[1, 1, 2, 2, 3, 3]])
close(e["table"][:, 3], [0.5, 0.8, 0.9, 0.95, 0.98, 1.0])
close(e["table"][:, 0], [1, 2, 3, 4, 5, 6])
s = e["s"].data[0][0]
close(s["counts"], [[2, 2, 2]])
close(s["valueShare"], [[0.8, 0.15, 0.05]])
close(s["total"], [[100]])

# Unsorted input: classes follow the original order.
e = env("cls = abcclass([2 50 3 30 5 10]);")
close(e["cls"], [[3, 1, 3, 1, 2, 2]])

# Custom thresholds [0.5 0.9]: cum-before 0,.5,.8,.9,.95 -> A B B C C C.
e = env("cls = abcclass([50 30 10 5 3 2], [0.5 0.9]);")
close(e["cls"], [[1, 2, 2, 3, 3, 3]])

# Single dominant item is class A.
e = env("cls = abcclass([100]);")
close(e["cls"], [[1]])

expect_error("abcclass([10 -5 3]);")
expect_error("abcclass([0 0 0]);")
expect_error("abcclass([10 5], [0.95 0.8]);")
expect_error("abcclass([10 5], [0.8 1.2]);")
print("test_ext_phase231: OK")
