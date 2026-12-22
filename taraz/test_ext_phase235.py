"""Phase 235 tests: doe2k."""
import numpy as np
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def close(a, b, tol=1e-10):
    assert np.allclose(np.asarray(a, dtype=float),
                       np.asarray(b, dtype=float), atol=tol, rtol=0), (a, b)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


X = "[-1 -1; 1 -1; -1 1; 1 1]"
# y in standard order: mean 14, effects A=6, B=4, AB=2 by hand;
# SS = contrast^2/4 = 36, 16, 4; total SS 56; no replicates.
e = env(f"[t, eff, s] = doe2k({X}, [10 14 12 20]);")
close(e["eff"], [[6, 4, 2]])
close(e["t"][:, 0], [1, 2, 3])
close(e["t"][:, 2], [36, 16, 4])
assert np.all(np.isnan(e["t"][:, 4]))
close(e["s"].data[0][0]["grandMean"], [[14]])
close(e["s"].data[0][0]["totalSS"], [[56]])
assert e["s"].data[0][0]["termNames"].data == [["A", "B", "AB"]]

# Two replicates per cell, cell means as above, each cell spread +-1:
# SSE = 4 cells * 2 = 8, df = 4, MSE = 2; SS doubles with replicates
# (72, 32, 8), so F = SS/MSE = 36, 16, 4.
e = env(f"[t, eff, s] = doe2k([{X}; {X}], "
        "[9 13 11 19 11 15 13 21]);")
close(e["eff"], [[6, 4, 2]])
close(e["s"].data[0][0]["errorSS"], [[8]])
close(e["s"].data[0][0]["mse"], [[2]])
close(e["t"][:, 2], [72, 32, 8])
close(e["t"][:, 4], [36, 16, 4])
assert 0 < e["t"][0, 5] < 0.05  # F(1,4)=36 is significant at 5%
assert e["t"][2, 5] > 0.1       # F(1,4)=4 is not

# One factor: effect is the mean difference 16-10=6... y=[10 16].
e = env("[t, eff] = doe2k([-1; 1], [10 16]);")
close(e["eff"], [[6]])
close(e["t"][:, 2], [18])

expect_error(f"doe2k({X}, [10 14 12]);")
expect_error("doe2k([-1 0; 1 -1; -1 1; 1 1], [1 2 3 4]);")
expect_error("doe2k([-1 -1; -1 -1; -1 1; 1 1], [1 2 3 4]);")
print("test_ext_phase235: OK")
