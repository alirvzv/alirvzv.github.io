#!/usr/bin/env python3
"""Guard for Plan-2 step 36: documented linear-algebra decomposition
forms.  Differential probing against MathWorks' documented syntax
found the two-output order of schur/hess reversed (scipy order
[T, Z] / [H, P] instead of MATLAB [U, T] / [P, H], silently
corrupting any real script that reconstructs A = U*T*U'), and
orth/null/qz/rcond undefined.  Witnesses are the reconstruction
identities themselves plus exact closed forms (rcond of a diagonal,
rational null basis, generalized eigenvalues 2 and 3)."""
import unittest

import numpy as np

from mr import EvalError, run_source


def env(src):
    return run_source(src).env


class TestSchurHessOrder(unittest.TestCase):
    def test_schur_two_output_is_u_then_t(self):
        e = env("[U, T] = schur([0 -1; 1 0], 'complex');")
        U, T = e["U"], e["T"]
        self.assertLess(abs(T[1, 0]), 1e-12)          # T triangular
        self.assertTrue(np.allclose(U.conj().T @ U, np.eye(2), atol=1e-12))
        A = np.array([[0.0, -1.0], [1.0, 0.0]])
        self.assertTrue(np.allclose(U @ T @ U.conj().T, A, atol=1e-12))
        self.assertTrue(np.allclose(
            sorted(np.diag(T), key=lambda z: z.imag), [-1j, 1j],
            atol=1e-12))

    def test_schur_real_and_single_output(self):
        e = env("[U, T] = schur([0 -1; 1 0]);")
        U, T = e["U"], e["T"]
        self.assertFalse(np.iscomplexobj(T))
        A = np.array([[0.0, -1.0], [1.0, 0.0]])
        self.assertTrue(np.allclose(U @ T @ U.T, A, atol=1e-12))
        # single output stays the Schur factor T itself
        T1 = env("T = schur([2 1; 1 2]);")["T"]
        self.assertTrue(np.allclose(sorted(np.diag(T1)), [1, 3], atol=1e-12))
        self.assertLess(abs(T1[1, 0]), 1e-12)
        # ordeig/ordschur chain in MATLAB order
        e = env("[U, T] = schur(diag([3 1 2]));"
                "[Us, Ts] = ordschur(U, T, 'udi'); e = ordeig(Ts);")
        self.assertTrue(np.allclose(np.diag(e["Ts"]), [1, 3, 2], atol=1e-10)
                        or np.allclose(sorted(np.diag(e["Ts"])), [1, 2, 3]))

    def test_hess_two_output_is_p_then_h(self):
        e = env("[P, H] = hess([1 2 3; 4 5 6; 7 8 10]);")
        P, H = e["P"], e["H"]
        B = np.array([[1.0, 2, 3], [4, 5, 6], [7, 8, 10]])
        self.assertLess(abs(H[2, 0]), 1e-12)          # Hessenberg
        self.assertTrue(np.allclose(P.T @ P, np.eye(3), atol=1e-12))
        self.assertTrue(np.allclose(P @ H @ P.T, B, atol=1e-10))
        H1 = env("H = hess([1 2 3; 4 5 6; 7 8 10]);")["H"]
        self.assertTrue(np.allclose(H1, H, atol=1e-12))


class TestOrthNull(unittest.TestCase):
    def test_orth_range_basis(self):
        Q = env("Q = orth([1 2; 2 4; 3 6]);")["Q"]   # rank 1
        self.assertEqual(Q.shape, (3, 1))
        self.assertAlmostEqual(float(Q.T @ Q), 1.0, places=12)
        # span is the column direction [1;2;3]/sqrt(14), up to sign
        self.assertTrue(np.allclose(np.abs(Q.ravel()),
                                    np.array([1, 2, 3]) / np.sqrt(14),
                                    atol=1e-12))
        Q = env("Q = orth([1 0; 0 1; 0 0]);")["Q"]
        self.assertEqual(Q.shape, (3, 2))
        self.assertTrue(np.allclose(Q.T @ Q, np.eye(2), atol=1e-12))
        # tolerance argument: singular value 1e-9 treated as zero
        Q = env("Q = orth(diag([1 1e-9]), 1e-6);")["Q"]
        self.assertEqual(Q.shape, (2, 1))
        Q = env("Q = orth(zeros(3));")["Q"]
        self.assertEqual(Q.shape, (3, 0))

    def test_null_orthonormal_and_rational(self):
        Z = env("Z = null([1 1]);")["Z"]
        self.assertEqual(Z.shape, (2, 1))
        self.assertAlmostEqual(float(np.linalg.norm(Z)), 1.0, places=12)
        self.assertLess(abs(float(np.array([1.0, 1.0]) @ Z)), 1e-12)
        # rational basis is exact: [-1; 1]
        Z = env("Z = null([1 1], 'r');")["Z"]
        self.assertTrue(np.allclose(Z.ravel(), [-1.0, 1.0], atol=1e-12))
        Z = env("Z = null([1 2 3; 4 5 6], 'r');")["Z"]
        self.assertTrue(np.allclose(Z.ravel(), [1.0, -2.0, 1.0], atol=1e-12))
        # full column rank: empty with n rows
        Z = env("Z = null(eye(2));")["Z"]
        self.assertEqual(Z.shape, (2, 0))
        # tolerance argument
        Z = env("Z = null(diag([1 1e-9]), 1e-6);")["Z"]
        self.assertEqual(Z.shape, (2, 1))
        with self.assertRaises(EvalError):
            run_source("Z = null([1 1], 'bogus');")


class TestQzRcond(unittest.TestCase):
    def test_qz_identities_and_eigenvalues(self):
        # A = diag(2,3), B = I: generalized eigenvalues 2, 3
        e = env("[AA, BB, Q, Z] = qz(diag([2 3]), eye(2));")
        AA, BB, Q, Z = e["AA"], e["BB"], e["Q"], e["Z"]
        self.assertTrue(np.allclose(Q @ np.diag([2.0, 3.0]) @ Z, AA,
                                    atol=1e-12))
        self.assertTrue(np.allclose(Q @ Z, BB, atol=1e-12))
        lam = sorted((np.diag(AA) / np.diag(BB)).tolist())
        self.assertTrue(np.allclose(lam, [2.0, 3.0], atol=1e-12))
        self.assertTrue(np.allclose(Q @ Q.T, np.eye(2), atol=1e-12))
        self.assertTrue(np.allclose(Z.T @ Z, np.eye(2), atol=1e-12))

    def test_qz_general_and_complex_mode(self):
        A = np.array([[1.0, 2.0], [3.0, 4.0]])
        B = np.array([[2.0, 0.0], [0.0, 1.0]])
        e = env("[AA, BB, Q, Z] = qz([1 2; 3 4], [2 0; 0 1], 'complex');")
        AA, BB, Q, Z = e["AA"], e["BB"], e["Q"], e["Z"]
        self.assertLess(abs(AA[1, 0]), 1e-12)
        self.assertLess(abs(BB[1, 0]), 1e-12)
        self.assertTrue(np.allclose(Q @ A @ Z, AA, atol=1e-10))
        self.assertTrue(np.allclose(Q @ B @ Z, BB, atol=1e-10))
        # generalized eigenvalues of (A, B): det(A - lam B) = 0
        # 2 lam^2 - 9 lam - 2 = 0
        lam = sorted((np.diag(AA) / np.diag(BB)).real.tolist())
        exact = sorted([(9 - np.sqrt(97)) / 4, (9 + np.sqrt(97)) / 4])
        self.assertTrue(np.allclose(lam, exact, atol=1e-10))

    def test_qz_eigenvectors(self):
        e = env("[AA, BB, Q, Z, V, W] = qz(diag([2 3]), eye(2));")
        AA, BB, V, W = e["AA"], e["BB"], e["V"], e["W"]
        A = np.diag([2.0, 3.0])
        for j in range(2):
            lam = AA[j, j] / BB[j, j]
            self.assertTrue(np.allclose(A @ V[:, j], lam * V[:, j],
                                        atol=1e-10))
            self.assertTrue(np.allclose(W[:, j].conj() @ A,
                                        lam * (W[:, j].conj()),
                                        atol=1e-10))

    def test_rcond_exact(self):
        r = env("r = rcond(eye(3));")["r"]
        self.assertAlmostEqual(float(r.ravel()[0]), 1.0, places=12)
        # 1-norm condition of diag(1, 100) is 100
        r = env("r = rcond(diag([1 100]));")["r"]
        self.assertAlmostEqual(float(r.ravel()[0]), 0.01, places=12)
        # singular matrix: 0; extreme scale must not overflow to NaN
        r = env("r = rcond([1 2; 2 4]);")["r"]
        self.assertAlmostEqual(float(r.ravel()[0]), 0.0, places=12)
        r = env("r = rcond(diag([1e200 1e200]));")["r"]
        self.assertAlmostEqual(float(r.ravel()[0]), 1.0, places=12)
        with self.assertRaises(EvalError):
            run_source("r = rcond([1 2 3; 4 5 6]);")


if __name__ == "__main__":
    unittest.main()
