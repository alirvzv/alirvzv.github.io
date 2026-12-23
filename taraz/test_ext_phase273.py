#!/usr/bin/env python3
"""Phase 273 tests: ordschur / ordeig."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# ordeig reads a 2x2 rotation block as +-i.
e = run_source("e = ordeig([0 -1 0; 1 0 0; 0 0 5]);").env["e"].ravel()
assert np.allclose(sorted(e, key=lambda z: (z.real, z.imag)),
                   [-1j, 1j, 5], atol=1e-12)
# Select eigenvalues < 1 in magnitude from diag(3,1,2): only... none
# is <1, so use 'lhp' on diag(-2, 1, -3): -2,-3 move first.
env = run_source(
    "A = diag([-2 1 -3]); [U, T] = schur(A); "
    "[Us, Ts] = ordschur(U, T, 'lhp'); e = ordeig(Ts);").env
e = env["e"].ravel()
assert set(np.round(e[:2], 10)) == {-2.0, -3.0} and abs(e[2] - 1) < 1e-10
# Reconstruction and orthogonality preserved.
Us, Ts = env["Us"], env["Ts"]
assert np.allclose(Us @ Ts @ Us.T, np.diag([-2, 1, -3]), atol=1e-10)
assert np.allclose(Us.T @ Us, np.eye(3), atol=1e-10)
# Logical select on a non-diagonal matrix: eigenvalues 1,2,3 of a
# companion-like matrix; select the eigenvalue 2 (find its position
# through ordeig first, in the test, independently).
A = np.array([[0.0, 0.0, 6.0], [1.0, 0.0, -11.0], [0.0, 1.0, 6.0]])
assert np.allclose(sorted(np.linalg.eigvals(A).real), [1, 2, 3])
env = run_source(
    "A = [0 0 6; 1 0 -11; 0 1 6]; [U, T] = schur(A); e0 = ordeig(T); "
    "sel = abs(e0 - 2) < 1e-8; [Us, Ts] = ordschur(U, T, sel); "
    "e = ordeig(Ts);").env
assert abs(env["e"].ravel()[0] - 2) < 1e-9
assert np.allclose(env["Us"] @ env["Ts"] @ env["Us"].T, A, atol=1e-9)
# Invariant subspace: A * Us(:,1) = 2 * Us(:,1).
u1 = env["Us"][:, 0]
assert np.linalg.norm(A @ u1 - 2 * u1) < 1e-9
# Complex Schur reordering with 'udo'.
env = run_source(
    "[U, T] = schur(diag([0.5 2]), 'complex'); "
    "[Us, Ts] = ordschur(U, T, 'udo'); e = ordeig(Ts);").env
assert abs(env["e"].ravel()[0] - 2) < 1e-10
expect_error("e = ordeig([1 0; 1 1; 0 0]);")
expect_error("[U, T] = schur([0 -1; 1 0]); "
             "[Us, Ts] = ordschur(U, T, [1; 0]);")
expect_error("[U, T] = schur(eye(2)); [Us, Ts] = ordschur(U, T, 'xyz');")
print("phase 273 ordschur: all tests passed")
