#!/usr/bin/env python3
"""Phase 782 tests: varselect + grangercausality.

Data from a known VAR(1): y1 = 0.6*y1(-1) + 0.3*y2(-1) + e1,
y2 = 0.5*y2(-1) + e2 (x=y2 drives y=y1, no feedback), fixed seed.
BIC must pick lag 1; Granger x->y significant, y->x not.
"""
import numpy as np

from mr import run_source, EvalError


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


rng = np.random.default_rng(9)
n = 400
Y = np.empty((n, 2))
Y[0] = [0.0, 0.0]
for t in range(1, n):
    Y[t, 0] = 0.6 * Y[t - 1, 0] + 0.3 * Y[t - 1, 1] \
        + rng.standard_normal()
    Y[t, 1] = 0.5 * Y[t - 1, 1] + rng.standard_normal()
y_src = "[" + "; ".join(f"{r[0]!r} {r[1]!r}" for r in Y) + "]"
env = run_source(f"[bestLag, info] = varselect({y_src}, 6);").env
assert float(env["bestLag"][0, 0]) == 1.0
info = env["info"].data[0][0]
assert field(info, "bestLagBic") == 1.0
bic = [float(v) for v in info["bic"][0]]
assert len(bic) == 7
assert bic[1] == min(bic)
assert bic[0] > bic[1]
# Granger: x = Y(:,2) drives y = Y(:,1), not the reverse.
y1 = "[" + " ".join(repr(float(v)) for v in Y[:, 0]) + "]"
y2 = "[" + " ".join(repr(float(v)) for v in Y[:, 1]) + "]"
env = run_source(
    f"[F, info] = grangercausality({y1}, {y2}, 2);").env
info = env["info"].data[0][0]
assert float(env["F"][0, 0]) > 5.0
assert field(info, "pValue") < 0.001
assert field(info, "causes5pct") == 1.0
assert field(info, "reversePValue") > 0.05
expect_error("[bestLag, info] = varselect([1; 2; 3], 2);")
expect_error(f"[F, info] = grangercausality({y1}, [1 2 3], 2);")
expect_error("[F, info] = grangercausality(ones(1, 50),"
             " cumsum(ones(1, 50)), 2);")
print("phase 782 varselect+grangercausality: all tests passed")
