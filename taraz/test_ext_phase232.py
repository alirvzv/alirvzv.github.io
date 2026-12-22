"""Phase 232 tests: queuenet2."""
import math
import numpy as np
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def close(a, b, tol=1e-10):
    assert np.allclose(np.asarray(a, dtype=float),
                       np.asarray(b, dtype=float), atol=tol, rtol=0), (a, b)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Two single-server nodes in a cycle, N=2: states (2,0),(1,1),(0,2)
# are equiprobable, so L=1 each, X=G(1)/G(2)=2/3, R=L/X=1.5.
e = env("[t, s] = queuenet2([1 1], [0 1; 1 0], 2);")
close(e["t"], [[1, 2 / 3, 1, 2 / 3, 1.5],
               [1, 2 / 3, 1, 2 / 3, 1.5]])
close(e["s"].data[0][0]["logG"], [[math.log(3)]])
close(e["s"].data[0][0]["totalMeanNumber"], [[2]])

# N=1: the single customer is at each node half the time.
e = env("t = queuenet2([1 1], [0 1; 1 0], 1);")
close(e["t"][:, 2], [0.5, 0.5])
close(e["t"][:, 1], [0.5, 0.5])

# Two servers per node, N=2: state weights 1/2, 1, 1/2, so L=1,
# X=1, utilisation per server 1/2, R=1.
e = env("t = queuenet2([1 1], [0 1; 1 0], 2, [2 2]);")
close(e["t"], [[1, 1, 1, 0.5, 1], [1, 1, 1, 0.5, 1]])

# Faster second node (mu=2): visit ratios still 1,1; factors give
# L1=4/7? states weights (2,0)=1,(1,1)=1/2,(0,2)=1/4, G=7/4,
# L1=(2+1/2)/(7/4)=10/7, L2=4/7, X=G(1)/G(2)=(3/2)/(7/4)=6/7.
e = env("[t, s] = queuenet2([1 2], [0 1; 1 0], 2);")
close(e["t"][:, 2], [10 / 7, 4 / 7])
close(e["t"][:, 1], [6 / 7, 6 / 7])
close(e["t"][:, 3], [6 / 7, 3 / 7])

expect_error("queuenet2([1 1], [0 0.5; 1 0], 2);")
expect_error("queuenet2([1 0], [0 1; 1 0], 2);")
expect_error("queuenet2([1 1], [0 1; 1 0], 2.5);")
expect_error("queuenet2([1 1], [0 1; 1 0], 2, [1 0]);")
print("test_ext_phase232: OK")
