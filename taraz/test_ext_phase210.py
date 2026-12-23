#!/usr/bin/env python3
"""Phase 210 tests: schur/hess/balance/rsf2csf reconstructions."""
import numpy as np

from mr import EvalError, run_source


def val(src, var):
    return run_source(src).env[var]


A = np.array([[0.0, -1.0], [1.0, 0.0]])  # rotation, eigenvalues +-i
src = "[Z, T] = schur([0 -1; 1 0], 'complex');"
T, Z = val(src, "T"), val(src, "Z")
assert abs(T[1, 0]) < 1e-12                       # upper triangular
assert np.allclose(sorted(np.diag(T), key=lambda z: z.imag), [-1j, 1j],
                   atol=1e-12)
assert np.allclose(Z @ T @ Z.conj().T, A, atol=1e-12)
assert np.allclose(Z.conj().T @ Z, np.eye(2), atol=1e-12)
# Real Schur keeps the 2x2 rotation block and still reconstructs.
src = "[Z, T] = schur([0 -1; 1 0]);"
T, Z = val(src, "T"), val(src, "Z")
assert not np.iscomplexobj(T)
assert np.allclose(Z @ T @ Z.T, A, atol=1e-12)
# Symmetric matrix: real Schur is diagonal with the eigenvalues 1, 3.
T = val("T = schur([2 1; 1 2]);", "T")
assert np.allclose(sorted(np.diag(T)), [1, 3], atol=1e-12)
assert abs(T[1, 0]) < 1e-12

# Hessenberg: zeros below the first subdiagonal, exact reconstruction.
B = np.array([[1.0, 2, 3], [4, 5, 6], [7, 8, 10]])
src = "[P, H] = hess([1 2 3; 4 5 6; 7 8 10]);"
Hm, P = val(src, "H"), val(src, "P")
assert abs(Hm[2, 0]) < 1e-12
assert np.allclose(P @ Hm @ P.T, B, atol=1e-10)
assert np.allclose(P.T @ P, np.eye(3), atol=1e-12)

# Balancing [1 1000; 0.001 2]: LAPACK scales by diag(128, 0.25), giving
# B = [1, 1000*0.25/128; 0.001*128/0.25, 2] = [1 1.953125; 0.512 2].
src = "[T, B] = balance([1 1000; 0.001 2]);"
T, Bm = val(src, "T"), val(src, "B")
assert np.allclose(Bm, [[1, 1.953125], [0.512, 2]], atol=1e-12)
assert np.allclose(np.diag(T), [128, 0.25])
A2 = np.array([[1.0, 1000], [0.001, 2]])
assert np.allclose(np.linalg.solve(T, A2 @ T), Bm, atol=1e-10)
# Single output is the balanced matrix itself.
assert np.allclose(val("B = balance([1 1000; 0.001 2]);", "B"), Bm)
# Permutation isolates the 5: balanced form is block triangular.
Bm = val("B = balance([5 0 0; 0 1 1000; 0 0.001 2]);", "B")
assert np.allclose(sorted(np.diag(Bm)), [1, 2, 5], atol=1e-12)
assert np.allclose(Bm, [[2, 0.512, 0], [1.953125, 1, 0], [0, 0, 5]],
                   atol=1e-12)

# Real -> complex Schur conversion of the rotation.
src = "[Z, T] = schur([0 -1; 1 0]); [Uc, Tc] = rsf2csf(Z, T);"
Uc, Tc = val(src, "Uc"), val(src, "Tc")
assert abs(Tc[1, 0]) < 1e-12
assert np.allclose(Uc @ Tc @ Uc.conj().T, A, atol=1e-12)
assert np.allclose(sorted(np.diag(Tc), key=lambda z: z.imag), [-1j, 1j],
                   atol=1e-12)

for bad in ("schur([1 2 3; 4 5 6]);", "schur([1 0; 0 1], 'bogus');",
            "hess([1 nan; 0 1]);", "balance([1 2 3]);",
            "rsf2csf(eye(3), [1 0 0; 0 1 0; 1 0 1]);"):
    try:
        run_source(bad)
        raise AssertionError(f"expected EvalError: {bad}")
    except EvalError:
        pass

print("test_ext_phase210: all passed")
