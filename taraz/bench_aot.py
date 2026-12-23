#!/usr/bin/env python3
"""Measured AOT prototype: interpreter vs compiled binary, same load.

Plan-2 speed axis, step 16. Hot loops from bench_vs_python.py
(step 15), transpiled by aot.py to C and compiled with cc -O2.
Correctness first: compiled output must match the interpreter and
the closed form before any timing is believed. Binary timing is
end-to-end process time (startup included); compile time is the
one-time cost, reported separately. Median of repeats after warmup.

    python3 bench_aot.py [repeats]
"""
import math
import statistics
import subprocess
import sys
import tempfile
import time

from aot import compile_binary, run_aot
from mr import run_source

CASES = [
    ("scalar for loop 100k",
     "s=0; for i=1:100000\n s=s+i;\nend\n", "s",
     100000 * 100001 / 2),
    ("indexed assign 20k",
     "a=zeros(1,20000); for i=1:20000\n a(i)=i*i;\nend\ns=sum(a);\n",
     "s", 20000 * 20001 * 40001 / 6),
    ("EOQ sweep 10k (IE)",
     "s=0; for d=1000:10999\n s=s+sqrt(2*d*50/2);\nend\n", "s",
     sum(math.sqrt(2 * d * 50 / 2) for d in range(1000, 11000))),
    ("user function call 20k",
     "function y=sq(x)\n y=x*x+1;\nend\ns=0;\n"
     "for i=1:20000\n s=s+sq(i);\nend\n", "s",
     20000 * 20001 * 40001 / 6 + 20000),
    ("small matmul 8x8 x5000",
     "a=zeros(8,8); b=zeros(8,8);"
     " for i=1:8\n for j=1:8\n a(i,j)=i+j; b(i,j)=i-j;\n end\n end\n"
     "s=0; for k=1:5000\n c=a*b; s=s+c(1,1);\nend\n", "s",
     5000 * sum(j * j - 1 for j in range(1, 9))),
    ("scalar loop 10M (hot)",
     "s=0; for i=1:10000000\n s=s+i*0.5;\nend\n", "s",
     0.5 * 10000000 * 10000001 / 2),
]


def _median_ms(fn, repeats):
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(times)


def run(repeats=5):
    rows = []
    for name, src, var, expected in CASES:
        interp = float(run_source(src).env[var].ravel()[0])
        if not math.isclose(interp, expected, rel_tol=1e-9):
            raise AssertionError(f"{name}: interpreter {interp} != {expected}")
        with tempfile.TemporaryDirectory(prefix="taraz-aot-bench-") as td:
            start = time.perf_counter()
            bin_path = compile_binary(src, var, workdir=td)
            compile_ms = (time.perf_counter() - start) * 1000.0
            out = subprocess.run([bin_path], capture_output=True, text=True)
            compiled = float(out.stdout.strip())
            if not math.isclose(compiled, expected, rel_tol=1e-9):
                raise AssertionError(
                    f"{name}: compiled {compiled} != {expected}")
            interp_ms = _median_ms(lambda: run_source(src), repeats)
            binary_ms = _median_ms(
                lambda: subprocess.run([bin_path], capture_output=True),
                repeats)
        rows.append({"name": name, "interp_ms": interp_ms,
                     "binary_ms": binary_ms, "compile_ms": compile_ms,
                     "speedup": interp_ms / binary_ms if binary_ms else 0.0})
    return rows


def cache_run(repeats=5):
    """Step 18: same program through run_aot, cold cache vs warm.

    Cold pays the one-time compile; warm must compile nothing, so
    its end-to-end time is process startup plus the loop itself.
    Both answers are verified against the closed form first.
    """
    name, src, var, expected = CASES[0]
    with tempfile.TemporaryDirectory(prefix="taraz-aot-cache-") as td:
        start = time.perf_counter()
        value, path = run_aot(src, var, cache_dir=td)
        cold_ms = (time.perf_counter() - start) * 1000.0
        if path != "compiled" or not math.isclose(value, expected,
                                                  rel_tol=1e-9):
            raise AssertionError(f"cache cold: {value} via {path}")
        warm_ms = _median_ms(lambda: run_aot(src, var, cache_dir=td),
                             repeats)
        value, path = run_aot(src, var, cache_dir=td)
        if path != "compiled" or not math.isclose(value, expected,
                                                  rel_tol=1e-9):
            raise AssertionError(f"cache warm: {value} via {path}")
    return {"name": name, "cold_ms": cold_ms, "warm_ms": warm_ms,
            "speedup": cold_ms / warm_ms if warm_ms else 0.0}


def main(argv):
    repeats = int(argv[1]) if len(argv) > 1 else 5
    print(f"{'case':<26} {'interp ms':>10} {'binary ms':>10}"
          f" {'speedup':>9} {'compile ms':>11}")
    for row in run(repeats):
        print(f"{row['name']:<26} {row['interp_ms']:>10.1f}"
              f" {row['binary_ms']:>10.2f} {row['speedup']:>8.0f}x"
              f" {row['compile_ms']:>11.0f}")
    cache = cache_run(repeats)
    print(f"cache {cache['name']}: cold {cache['cold_ms']:.1f} ms,"
          f" warm {cache['warm_ms']:.2f} ms"
          f" ({cache['speedup']:.0f}x, compile paid once)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
