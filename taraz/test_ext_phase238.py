"""Phase 238 tests: forecastsel."""
import numpy as np
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def close(a, b, tol=1e-8):
    assert np.allclose(np.asarray(a, dtype=float),
                       np.asarray(b, dtype=float), atol=tol, rtol=0), (a, b)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Perfect linear trend y = 10 + 2t: trend model wins, next values
# at t=21,22,23 are 52, 54, 56; validation RMSE ~ 0.
e = env("[t, f, s] = forecastsel(10 + 2*(1:20), 3);")
close(e["f"], [[52, 54, 56]], tol=1e-6)
close(e["s"].data[0][0]["chosen"], [[5]])
assert e["s"].data[0][0]["chosenName"] == "trend"
close(e["s"].data[0][0]["holdoutSize"], [[4]])
assert e["t"].shape == (6, 5)
close(e["t"][:, 0], [1, 2, 3, 4, 5, 6])
assert e["t"][4, 3] < 1e-6            # trend validation RMSE
assert e["t"][0, 3] > 10              # mean model is far off

# Constant series: every model is perfect; the AIC tie-break picks
# the naive model (fewest parameters), forecast stays 5.
e = env("[t, f, s] = forecastsel(5*ones(1,20), 2);")
close(e["f"], [[5, 5]])
close(e["s"].data[0][0]["chosen"], [[2]])

# Default horizon is 3.
e = env("[t, f, s] = forecastsel(10 + 2*(1:20));")
assert e["f"].shape == (1, 3)

# Noisy level series: forecast near the level, all AICs finite.
y = [10, 11, 9, 10, 12, 9, 11, 10, 9, 11, 10, 12, 9, 10, 11, 10]
e = env(f"[t, f, s] = forecastsel({y}, 2);")
assert np.all(np.isfinite(e["t"][:, 1]))
assert np.all(np.abs(e["f"] - 10.3) < 3)

expect_error("forecastsel([1 2 3 4 5]);")
expect_error("forecastsel(1:20, 0);")
expect_error("forecastsel([1:19 NaN]);")
print("test_ext_phase238: OK")
