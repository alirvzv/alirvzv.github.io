#!/usr/bin/env python3
"""Phase 211 tests: gallery / hadamard / pascal / magic."""
import numpy as np

from mr import run_source, EvalError


def val(src, var="A"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# magic(3) is the classic Lo Shu square, sums 15
assert np.allclose(val("A = magic(3);"),
                   [[8, 1, 6], [3, 5, 7], [4, 9, 2]])
for n, total in ((4, 34), (6, 111), (10, 505)):
    m = val(f"A = magic({n});")
    assert np.allclose(m.sum(axis=1), total)
    assert np.allclose(m.sum(axis=0), total)
    assert np.trace(m) == total and np.trace(np.fliplr(m)) == total
    assert sorted(m.ravel()) == list(range(1, n * n + 1))

# hadamard: H*H' = n I, entries +-1 (Sylvester and Paley orders)
for n in (1, 2, 4, 8, 12, 20, 24, 40):
    h = val(f"A = hadamard({n});")
    assert set(np.unique(h)) <= {-1.0, 1.0}
    assert np.allclose(h @ h.T, n * np.eye(n))

# pascal(4) symmetric binomial; pascal(4,1) its Cholesky factor
assert np.allclose(val("A = pascal(4);"),
                   [[1, 1, 1, 1], [1, 2, 3, 4],
                    [1, 3, 6, 10], [1, 4, 10, 20]])
lower = val("A = pascal(4, 1);")
assert np.allclose(lower, [[1, 0, 0, 0], [1, 1, 0, 0],
                           [1, 2, 1, 0], [1, 3, 3, 1]])
assert np.allclose(lower @ lower.T, val("A = pascal(4);"))
assert np.allclose(val("A = pascal(3, 2);"), lower[:3, :3].T)

# gallery hand values
assert np.allclose(val("A = gallery('frank', 4);"),
                   [[4, 3, 2, 1], [3, 3, 2, 1],
                    [0, 2, 2, 1], [0, 0, 1, 1]])
assert abs(np.linalg.det(val("A = gallery('frank', 5);")) - 1) < 1e-9
assert np.allclose(val("A = gallery('minij', 3);"),
                   [[1, 1, 1], [1, 2, 2], [1, 2, 3]])
assert np.allclose(val("A = gallery('kms', 3, 0.5);"),
                   [[1, .5, .25], [.5, 1, .5], [.25, .5, 1]])
assert np.allclose(val("A = gallery('cauchy', [1 2]);"),
                   [[1 / 2, 1 / 3], [1 / 3, 1 / 4]])
assert np.allclose(val("A = gallery('circul', [1 2 3]);"),
                   [[1, 2, 3], [3, 1, 2], [2, 3, 1]])
assert np.allclose(val("A = gallery('lehmer', 3);"),
                   [[1, 1 / 2, 1 / 3], [1 / 2, 1, 2 / 3],
                    [1 / 3, 2 / 3, 1]])
assert np.allclose(val("A = gallery('pei', 2, 3);"), [[4, 1], [1, 4]])
assert np.allclose(val("A = gallery('triw', 3, 2, 1);"),
                   [[1, 2, 0], [0, 1, 2], [0, 0, 1]])
assert np.allclose(val("A = gallery('tridiag', 3);"),
                   [[2, -1, 0], [-1, 2, -1], [0, -1, 2]])
assert np.allclose(val("A = gallery('gcdmat', 3);"),
                   [[1, 1, 1], [1, 2, 1], [1, 1, 3]])
# involutory / binomial / sampling / neumann properties
a = val("A = gallery('invol', 5);")
assert np.allclose(a @ a, np.eye(5), atol=1e-9)
a = val("A = gallery('binomial', 4);")
assert np.allclose(a @ a, 8 * np.eye(4), atol=1e-9)
eig = sorted(np.linalg.eigvals(val("A = gallery('sampling', 4);")).real)
assert np.allclose(eig, [0, 1, 2, 3], atol=1e-8)
a = val("A = gallery('neumann', 9);")
assert np.allclose(a.sum(axis=1), 0) and np.allclose(a, a.T)
a = val("A = gallery('orthog', 5);")
assert np.allclose(a @ a.T, np.eye(5), atol=1e-12)
assert abs(abs(np.linalg.det(val("A = gallery('dramadah', 6);")))
           - 1) < 1e-9
assert abs(np.linalg.det(val("A = gallery('dramadah', 6, 3);"))
           - 8) < 1e-9  # Fibonacci number
# house: H = I - beta v v' sends x to s e1
it = run_source("[v, b, s] = gallery('house', [3; 4; 0]);")
v, b, s = it.env["v"], it.env["b"][0, 0], it.env["s"][0, 0]
h = np.eye(3) - b * (v @ v.T)
assert np.allclose(h @ np.array([3.0, 4, 0]), [s, 0, 0])
assert s == -5.0
# poisson(2): 5-point Laplacian on 2x2 mesh
assert np.allclose(val("A = gallery('poisson', 2);"),
                   [[4, -1, -1, 0], [-1, 4, 0, -1],
                    [-1, 0, 4, -1], [0, -1, -1, 4]])
assert isinstance(val("A = gallery('list');"), str)

expect_error("A = magic(2);")
expect_error("A = hadamard(6);")
expect_error("A = pascal(0);")
expect_error("A = gallery('nosuchmatrix', 3);")
expect_error("A = gallery('cauchy', [1 -1]);")
expect_error("A = gallery('hanowa', 3);")

print("phase 211: all tests passed")
