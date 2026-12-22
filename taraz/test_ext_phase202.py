#!/usr/bin/env python3
"""Phase 202 tests: hotelling T2, hand-computed values."""
import numpy as np

from mr import EvalError, run_source


def val(src, var):
    return run_source(src).env[var]


# Corners of a square: mean (1,1), cov diag(4/3), so T2 = 2/(4/3) = 1.5.
# Phase-I UCL at alpha .05: ((4-1)^2/4) * Beta_.95(1, 1/2)
# = 2.25 * 0.9975 = 2.244375 (CDF of Beta(1,1/2) is 1-sqrt(1-x)).
src = "[t2, ucl, signal, info] = hotelling([0 0; 2 0; 0 2; 2 2], 'Alpha', 0.05);"
assert np.allclose(val(src, "t2").ravel(), [1.5, 1.5, 1.5, 1.5])
assert abs(val(src, "ucl")[0, 0] - 2.244375) < 1e-9
assert not val(src, "signal").any()
info = val(src, "info").data[0][0]
assert info["phase"][0, 0] == 1
assert np.allclose(info["mu"], [[1, 1]])
assert np.allclose(info["sigma"], [[4 / 3, 0], [0, 4 / 3]])

# Phase II, known mu=0, Sigma=I: T2 of (3,4) is 25; chi2_.95(2)=5.9915.
src = ("[t2, ucl, signal] = hotelling([3 4; 0 0], 'Phase', 2, "
       "'Mu', [0 0], 'Sigma', eye(2), 'Alpha', 0.05);")
assert np.allclose(val(src, "t2").ravel(), [25, 0])
assert abs(val(src, "ucl")[0, 0] - 5.991464547107979) < 1e-9
assert val(src, "signal").ravel().tolist() == [True, False]

# Phase II with estimated parameters, RefN=10, p=2, alpha .05:
# UCL = 2*11*9/(10*8) * F_.95(2,8) = 2.475 * 4.45897 = 11.036.
src = ("[t2, ucl] = hotelling([0 0], 'Phase', 2, 'Mu', [0 0], "
       "'Sigma', eye(2), 'Alpha', 0.05, 'RefN', 10);")
assert abs(val(src, "ucl")[0, 0] - 11.036) < 0.01

for bad in ("hotelling([1 2; 3 4]);",                    # m <= p phase I
            "hotelling([0 0; 1 1; 2 2; 3 3]);",          # singular cov
            "hotelling([1 2], 'Phase', 2);",              # missing Mu/Sigma
            "hotelling([0 0; 2 0; 0 2; 2 2], 'Alpha', 2);",
            "hotelling([0 0; 2 0; 0 2; 2 2], 'Phase', 3);"):
    try:
        run_source(bad)
        raise AssertionError(f"expected EvalError: {bad}")
    except EvalError:
        pass

print("test_ext_phase202: all passed")
