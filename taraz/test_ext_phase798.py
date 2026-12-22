#!/usr/bin/env python3
"""Phase 798 tests: leontief. Hand 2x2 fractions."""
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


# A = [[.2,.3],[.4,.1]], I-A det = .72-.12 = .6
# L = (1/.6)[[.9,.3],[.4,.8]], d=[100,50] -> x=[175, 400/3]
it = run_source("[x, st] = leontief([0.2 0.3; 0.4 0.1], [100; 50]);")
x = it.env["x"].ravel()
s = it.env["st"].data[0][0]
check("leontief x hand values", np.allclose(x, [175, 400 / 3],
                                            atol=1e-10))
check("leontief inverse hand values",
      np.allclose(s["inverse"], np.array([[0.9, 0.3], [0.4, 0.8]]) / 0.6,
                  atol=1e-12))
check("leontief multipliers column sums",
      np.allclose(s["multipliers"].ravel(),
                  [1.3 / 0.6, 1.1 / 0.6], atol=1e-12))
check("leontief balance x = A x + d",
      np.allclose(x, np.array([[.2, .3], [.4, .1]]) @ x + [100, 50],
                  atol=1e-10))
check("leontief total output",
      abs(s["totaloutput"][0, 0] - (175 + 400 / 3)) < 1e-10)
check("leontief spectral radius < 1",
      0 < s["spectralradius"][0, 0] < 1)

# zero technology: x = d, multipliers 1
it = run_source("[x, st] = leontief(zeros(3), [1; 2; 3]);")
s = it.env["st"].data[0][0]
check("leontief A=0 gives x=d",
      np.allclose(it.env["x"].ravel(), [1, 2, 3])
      and np.allclose(s["multipliers"].ravel(), [1, 1, 1]))

# unit shock to sector 2 final demand raises output by multiplier
it = run_source("[x, st] = leontief([0.2 0.3; 0.4 0.1], [100; 51]);")
check("leontief multiplier response",
      abs(np.sum(it.env["x"]) - (175 + 400 / 3) - 1.1 / 0.6) < 1e-10)

err("leontief non-productive", "[x, st] = leontief([0.9 0.9; 0.9 0.9],"
    " [1; 1]);")
err("leontief negative coefficient",
    "[x, st] = leontief([0.2 -0.3; 0.4 0.1], [1; 1]);")
err("leontief dimension mismatch",
    "[x, st] = leontief([0.2 0.3; 0.4 0.1], [1; 1; 1]);")

print(f"phase 798: {PASS} checks passed")
