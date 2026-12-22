#!/usr/bin/env python3
"""Phase 189 tests: csaps. Hand-computed values."""
import numpy as np

from mr import run_source, EvalError

PASS = 0


def check(name, cond):
    global PASS
    assert cond, f"FAILED: {name}"
    PASS += 1
    print(f"ok {PASS}: {name}")


def err(name, src):
    try:
        run_source(src)
    except EvalError:
        check(name, True)
        return
    check(name, False)


# p = 1 interpolates the data
it = run_source("x = 0:5; y = [0 1 0.5 2 1.5 3];"
                "pp = csaps(x, y, 1); v = fnval(pp, x);")
check("csaps p=1 interpolates",
      np.allclose(it.env["v"].ravel(), [0, 1, 0.5, 2, 1.5, 3], atol=1e-9))
check("csaps pp form", it.env["pp"].data[0][0]["form"] == "pp"
      and it.env["pp"].data[0][0]["coefs"].shape == (5, 4))

# p = 0 is the least-squares line: slope 0.6, intercept 0.1
it = run_source("v = csaps([0 1 2 3], [0 1 1 2], 0, [0 3]);")
check("csaps p=0 least-squares line", np.allclose(it.env["v"], [[0.1, 1.9]]))

# a straight line is reproduced for every p (zero roughness, zero error)
it = run_source("x = 0:6; y = 1 + 2*x;"
                "v = csaps(x, y, 0.3, [0.5 2.5 5.5]);")
check("csaps reproduces line", np.allclose(it.env["v"], [[2, 6, 12]],
                                           atol=1e-9))

# smoothing pulls values toward the underlying line as p decreases
it = run_source("x = 0:10; y = x + 0.5*(-1).^(0:10);"
                "v1 = csaps(x, y, 1, x); v2 = csaps(x, y, 0.01, x);"
                "e1 = sum((v1 - x).^2); e2 = sum((v2 - x).^2);")
check("csaps smaller p smooths more",
      it.env["e2"][0, 0] < it.env["e1"][0, 0] / 4)

# default p runs and stays between line and data in roughness terms
it = run_source("x = 0:8; y = sin(x); pp = csaps(x, y); v = fnval(pp, x);")
check("csaps default p", np.all(np.isfinite(it.env["v"]))
      and np.max(np.abs(it.env["v"].ravel() - np.sin(np.arange(9.)))) < 0.2)

# weights: huge weight on one point forces near-interpolation there
it = run_source("x = 0:4; y = [0 1 0 1 0];"
                "v = csaps(x, y, 0.5, 2, [1 1 1e6 1 1]);")
check("csaps weights honoured", abs(it.env["v"][0, 0]) < 0.01)

err("csaps p out of range", "pp = csaps(0:3, [0 1 1 2], 1.5);")
err("csaps x not increasing", "pp = csaps([0 2 1 3], [0 1 1 2], 0.5);")
err("csaps length mismatch", "pp = csaps(0:3, [0 1 2], 0.5);")
err("csaps bad weights", "pp = csaps(0:3, [0 1 1 2], 0.5, [], [1 -1 1 1]);")

print(f"phase 189: {PASS} checks passed")
