"""Phase 236 tests: rsm."""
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


GRID = "[-1 -1; 0 -1; 1 -1; -1 0; 0 0; 1 0; -1 1; 0 1; 1 1]"
# y = 10 + 2 x1 + 3 x2 - x1^2 - 2 x2^2 on the 3x3 grid.
e = env(f"[c, xs, s] = rsm({GRID}, [2 5 6 7 10 11 8 11 12]);")
close(e["c"].ravel(), [10, 2, 3, -1, -2, 0])
close(e["xs"], [[1, 0.75]])
d = e["s"].data[0][0]
close(d["predictedAtStationary"], [[12.125]])
close(d["eigenvalues"], [[-2, -1]])
close(d["natureCode"], [[1]])          # maximum
close(d["rSquared"], [[1]])
close(d["gradientAtCenter"], [[2, 3]])
# Steepest ascent direction (2,3)/sqrt(13); path step 2 doubles it.
close(d["steepestAscentDirection"], [[2 / np.sqrt(13), 3 / np.sqrt(13)]])
close(d["ascentPath"][4], [4 / np.sqrt(13), 6 / np.sqrt(13)])
close(d["ascentPath"][0], [0, 0])

# Saddle: y = 5 + x1^2 - x2^2, stationary at the origin.
y = [5 + a * a - b * b for a, b in
     [(-1, -1), (0, -1), (1, -1), (-1, 0), (0, 0), (1, 0),
      (-1, 1), (0, 1), (1, 1)]]
e = env(f"[c, xs, s] = rsm({GRID}, {y});")
close(e["xs"], [[0, 0]])
close(e["s"].data[0][0]["natureCode"], [[0]])
close(e["s"].data[0][0]["eigenvalues"], [[-1, 1]])

# Minimum with interaction: y = 1 + 2 x1^2 + 2 x2^2 + 2 x1 x2,
# B = [[2,1],[1,2]], eigenvalues 1 and 3, stationary at origin.
y = [1 + 2 * a * a + 2 * b * b + 2 * a * b for a, b in
     [(-1, -1), (0, -1), (1, -1), (-1, 0), (0, 0), (1, 0),
      (-1, 1), (0, 1), (1, 1)]]
e = env(f"[c, xs, s] = rsm({GRID}, {y});")
close(e["c"].ravel(), [1, 0, 0, 2, 2, 2])
close(e["s"].data[0][0]["natureCode"], [[-1]])
close(e["s"].data[0][0]["eigenvalues"], [[1, 3]])

expect_error(f"rsm({GRID}, [1 2 3]);")
expect_error("rsm([-1 -1; 1 -1; -1 1; 1 1], [1 2 3 4]);")
expect_error("rsm(zeros(9,2), ones(1,9));")
print("test_ext_phase236: OK")
