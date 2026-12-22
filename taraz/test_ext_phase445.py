#!/usr/bin/env python3
"""Phase 445 tests: eventtriggered. Saving and stability by hand."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src):
    return float(np.asarray(val(src, "q"), dtype=float)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


src = ("[t, x, u, info] = eventtriggered([0 1; 0 0], [0; 1], "
       "[1 1.4], [1; 0], 0.1, 10); ")
t = np.asarray(val(src + "q = t;", "q"), dtype=float).ravel()
x = np.asarray(val(src + "q = x;", "q"), dtype=float)
u = np.asarray(val(src + "q = u;", "q"), dtype=float).ravel()
ev = np.asarray(val(src + "q = info.eventTimes;", "q"),
                dtype=float).ravel()
nev = num(src + "q = info.nEvents;")
assert nev == len(ev) and ev[0] == 0.0
assert np.linalg.norm(x[-1]) < 0.01              # still regulates
# Huge communication saving vs the fine grid, no Zeno behaviour.
assert nev < len(t) / 50
assert num(src + "q = info.minInterEvent;") > 0.01
# Held control is piecewise constant between events: u changes
# only at event times (within one grid step).
du = np.where(np.abs(np.diff(u)) > 1e-12)[0]
for idx in du:
    assert np.min(np.abs(ev - t[idx + 1])) < 2e-3
# Trigger condition respected: between events the error stays
# below sigma*||x|| (one-step overshoot allowed).
K = np.array([1.0, 1.4])
for j in range(len(ev)):
    k0 = np.searchsorted(t, ev[j])
    k1 = np.searchsorted(t, ev[j + 1]) if j + 1 < len(ev) else len(t) - 1
    if k1 - k0 > 2:
        err = np.linalg.norm(x[k0:k1 - 1] - x[k0], axis=1)
        bound = 0.1 * np.linalg.norm(x[k0:k1 - 1], axis=1)
        assert np.all(err < bound + 0.01)

# Larger sigma -> fewer events; smaller sigma -> more, both stable.
def nev_of(sigma):
    src = (f"[t, x, u, info] = eventtriggered([0 1; 0 0], [0; 1], "
           f"[1 1.4], [1; 0], {sigma}, 10); ")
    return num(src + "q = info.nEvents;"), \
        num(src + "q = info.finalNorm;")
n_small, f_small = nev_of(0.02)
n_big, f_big = nev_of(0.3)
assert n_big < nev < n_small
assert f_small < 0.01 and f_big < 0.05

expect_error("[t,x,u,i] = eventtriggered([0 1;0 0], [0;1], [-1 -1], [1;0], 0.1, 10);")
expect_error("[t,x,u,i] = eventtriggered([0 1;0 0], [0;1], [1 1.4], [1;0], 0, 10);")
print("phase 445 eventtriggered: all tests passed")
