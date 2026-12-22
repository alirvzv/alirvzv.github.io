"""Phase 233 tests: relblock."""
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


# Stage 1 parallel: 1-(0.1)(0.2)=0.98; stage 2: 0.95; R=0.931.
# Birnbaum: I1=0.95*0.2, I2=0.95*0.1, I3=0.98.
e = env("[R, imp, tb, s] = relblock([0.9 0.8 0.95], [1 2; 3 0]);")
close(e["R"], [[0.931]])
close(e["imp"], [[0.19, 0.095, 0.98]])
close(e["tb"][:, 3], [0.19 * 0.9 / 0.931, 0.095 * 0.8 / 0.931, 1.0])
close(e["s"].data[0][0]["stageReliability"], [[0.98, 0.95]])
close(e["s"].data[0][0]["mostImportant"], [[3]])

# Pure series: R = 0.9*0.8 = 0.72, I = [0.8, 0.9].
e = env("[R, imp] = relblock([0.9 0.8], [1; 2]);")
close(e["R"], [[0.72]])
close(e["imp"], [[0.8, 0.9]])

# Pure parallel: R = 1-(0.1)(0.2) = 0.98, I = [0.2, 0.1].
e = env("[R, imp] = relblock([0.9 0.8], [1 2]);")
close(e["R"], [[0.98]])
close(e["imp"], [[0.2, 0.1]])

# Unused component has zero importance.
e = env("[R, imp] = relblock([0.9 0.5], [1]);")
close(e["R"], [[0.9]])
close(e["imp"], [[1, 0]])

expect_error("relblock([0.9 1.2], [1 2]);")
expect_error("relblock([0.9 0.8], [1 1]);")
expect_error("relblock([0.9 0.8], [1 3]);")
expect_error("relblock([0.9 0.8], [1 0; 0 0]);")
print("test_ext_phase233: OK")
