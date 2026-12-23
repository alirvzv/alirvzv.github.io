#!/usr/bin/env python3
"""Measured speed: Taraz vs raw Python/numpy on identical workloads.

Plan-2 axis 3 (measured speed). Every case runs the same computation
in Taraz (.m source through run_source, parse included) and in raw
Python (the natural way a Python user would write it: plain loops for
scalar work, numpy for vector work). Both results are checked against
a closed form before any timing is believed. Median of repeats after
one warmup. Numbers are this machine's; they are not promised
elsewhere. GNU Octave is not installed on this machine, so no Octave
column is claimed.

    python3 bench_vs_python.py [repeats]
"""
import math
import statistics
import sys
import time

import numpy as np

from mr import run_source


def _py_scalar_loop():
    s = 0.0
    for i in range(1, 100001):
        s += i
    return s


def _py_indexed_assign():
    a = [0.0] * 20000
    for i in range(1, 20001):
        a[i - 1] = i * i
    return sum(a)


def _py_user_call():
    def f(x):
        return x * 2
    s = 0.0
    for i in range(1, 20001):
        s += f(i)
    return s


def _py_vector_sum():
    return float(np.sum(np.arange(1, 1000001, dtype=float)))


def _py_matrix_solve():
    # deterministic 200x200 system, same construction both sides
    n = 200
    A = np.fromfunction(lambda i, j: 1.0 / (1.0 + np.abs(i - j)), (n, n))
    A[np.diag_indices(n)] += n
    b = np.ones(n)
    return float(np.sum(np.linalg.solve(A, b)))


def _py_eoq_sweep():
    # IE workload: EOQ over a demand grid, scalar loop both sides
    total = 0.0
    for d in range(1000, 11000):
        total += math.sqrt(2 * d * 50 / 2)
    return total


CASES = [
    ("scalar for loop 100k",
     "s=0; for i=1:100000\n s=s+i;\nend\n", "s",
     100000 * 100001 / 2, _py_scalar_loop),
    ("indexed assign 20k",
     "a=zeros(1,20000); for i=1:20000\n a(i)=i*i;\nend\ns=sum(a);\n",
     "s", 20000 * 20001 * 40001 / 6, _py_indexed_assign),
    ("user function call 20k",
     "function y=f(x)\n y=x*2;\nend\n"
     "s=0; for i=1:20000\n s=s+f(i);\nend\n",
     "s", float(20000 * 20001), _py_user_call),
    ("vectorized sum 1e6",
     "a=1:1000000; s=sum(a);\n", "s",
     1000000 * 1000001 / 2, _py_vector_sum),
    ("EOQ sweep 10k (IE)",
     "s=0; for d=1000:10999\n s=s+eoq(d,50,2);\nend\n", "s",
     _py_eoq_sweep(), _py_eoq_sweep),
]


def _median_ms(fn, repeats):
    fn()  # warmup
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(times)


def run(repeats=3):
    rows = []
    for name, src, var, expected, pyfn in CASES:
        got = float(run_source(src).env[var].ravel()[0])
        if not math.isclose(got, expected, rel_tol=1e-9):
            raise AssertionError(f"{name}: taraz {got} != {expected}")
        py_got = float(pyfn())
        if not math.isclose(py_got, expected, rel_tol=1e-9):
            raise AssertionError(f"{name}: python {py_got} != {expected}")
        taraz_ms = _median_ms(lambda: run_source(src), repeats)
        py_ms = _median_ms(pyfn, repeats)
        rows.append({"name": name, "taraz_ms": taraz_ms,
                     "python_ms": py_ms,
                     "ratio": taraz_ms / py_ms if py_ms else float("inf")})
    return rows


def main(argv):
    repeats = int(argv[1]) if len(argv) > 1 else 3
    print(f"{'case':<26} {'taraz ms':>10} {'python ms':>10} {'ratio':>8}")
    for row in run(repeats):
        print(f"{row['name']:<26} {row['taraz_ms']:>10.1f} "
              f"{row['python_ms']:>10.1f} {row['ratio']:>7.1f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
